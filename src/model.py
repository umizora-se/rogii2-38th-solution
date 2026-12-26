"""クエリ型の曲線デコーダ (CondLaneNet / Mask2Former を行方向に特化)。
U-Net で高解像度のピクセル特徴 F を作り、N 個のクエリがそれぞれ埋め込み e を出す。
logit(q, y, x) = e_q . F(y, x) を行ごとに x 方向 softmax して「曲線 q の各行の x」を得る。"""
import math, torch, torch.nn as nn, torch.nn.functional as Fn
import segmentation_models_pytorch as smp
from torch.utils.checkpoint import checkpoint


def sine_pos(h, w, d, device):
    """2D 正弦位置エンコーディング (h*w, d)。"""
    y = torch.arange(h, device=device, dtype=torch.float32)[:, None].expand(h, w)
    x = torch.arange(w, device=device, dtype=torch.float32)[None, :].expand(h, w)
    k = d // 4
    f = torch.exp(torch.arange(k, device=device, dtype=torch.float32) * (-math.log(10000.0) / k))
    pe = torch.cat([torch.sin(y[..., None] * f), torch.cos(y[..., None] * f),
                    torch.sin(x[..., None] * f), torch.cos(x[..., None] * f)], -1)
    return pe.reshape(h * w, d)


class MLP(nn.Module):
    def __init__(self, i, h, o):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))

    def forward(self, x):
        return self.net(x)


class CurveEnc(nn.Module):
    """曲線の形 (64 行おきの x と有無) -> クエリの埋め込み。途中の層の予測や、崩した正解をクエリに伝えるのに使う。"""
    K, STEP, NF = 25, 64, 8

    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(self.K * (2 * self.NF + 1), d), nn.GELU(), nn.Linear(d, d))

    def rows(self, device):
        return torch.arange(self.K, device=device) * self.STEP + self.STEP // 2     # 画像の行

    def forward(self, x, v):
        """x: (B,N,K) 画像座標の x, v: (B,N,K) 有無 0..1"""
        f = math.pi * 2.0 ** torch.arange(self.NF, device=x.device) / 2048.0
        a = x.float()[..., None] * f
        e = torch.cat([torch.sin(a), torch.cos(a)], -1) * v[..., None].float()
        return self.net(torch.cat([e.flatten(-2), v.float()], -1))


class FastGN(nn.GroupNorm):
    """GroupNorm と同じ計算を bf16 のまま行う (統計は 4 画素に 1 つで求める)。メモリの並び (NCHW / NHWC) のどちらでも写し替えなしで計算する"""
    def forward(self, x):
        if not torch.is_autocast_enabled(): return super().forward(x)
        with torch.autocast('cuda', enabled=False):
            B, C = x.shape[:2]; k = C // self.num_groups
            if x.is_contiguous(): z = x.reshape(B, C, -1)[:, :, ::4].float(); m = z.mean(2); s = (z * z).mean(2)
            else: z = x.permute(0, 2, 3, 1).reshape(B, -1, C)[:, ::4].float(); m = z.mean(1); s = (z * z).mean(1)
            m = m.view(B, -1, k).mean(2); s = (s.view(B, -1, k).mean(2) - m * m).clamp(min=0)
            a = self.weight[None] * torch.rsqrt(s + self.eps).repeat_interleave(k, 1); b = self.bias[None] - m.repeat_interleave(k, 1) * a
            return torch.addcmul(b[..., None, None].to(x.dtype), x, a[..., None, None].to(x.dtype))


class CtxHead(nn.Module):
    """曲線ごとの目印 (埋め込み)。縦に長い文脈と全体の文脈を見て、同じ曲線の画素が近い値になるように学習する (embed_pilot.py の Head と同じ形)。"""
    def __init__(self, d=256, c=64, e=16, ext=0, style=0):
        super().__init__()
        self.hi = nn.Conv2d(32, c, (3, 5), stride=(2, 1), padding=(1, 2)); self.ctx = nn.Conv2d(d, c, 1)
        self.blocks = nn.ModuleList([nn.Sequential(FastGN(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=(k, 1), dilation=(k, 1))) for k in (1, 2, 4, 8, 16)])
        self.ext = nn.ModuleList([nn.Sequential(FastGN(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=(k, 1), dilation=(k, 1))) for k in (32, 64, 8)[:ext]])     # 縦に見る範囲を広げる部品。最後を 0 で始めるので、初期値では無いのと同じ
        for b in self.ext: nn.init.zeros_(b[2].weight); nn.init.zeros_(b[2].bias)
        self.style = nn.Conv2d(style, c, 1) if style else None      # エンコーダの初段 (1/4 解像度、線の太さ・色・破線の情報が濃い) を直接見る。0 で始める
        if style: nn.init.zeros_(self.style.weight); nn.init.zeros_(self.style.bias)
        self.out = nn.Sequential(FastGN(8, c), nn.GELU(), nn.Conv2d(c, e, 1))

    def forward(self, dec, t32, f4=None, feat=False):
        x = self.hi(dec); x = x + Fn.interpolate(self.ctx(t32), size=x.shape[-2:], mode='bilinear', align_corners=False)
        if self.style is not None: x = x + Fn.interpolate(self.style(f4), size=x.shape[-2:], mode='bilinear', align_corners=False)
        for b in (*self.blocks, *self.ext): x = x + (checkpoint(b, x, use_reentrant=False) if self.training and x.requires_grad and getattr(self, 'ck', True) else b(x))
        return (self.out(x), x) if feat else self.out(x)


class CurveNet(nn.Module):
    def __init__(self, encoder='resnet34', weights='imagenet', n_queries=40, c_mask=32, d=256,
                 n_enc=2, n_dec=4, stride=2, fine=0, refine=0, proto=0, proto_it=1, proto_beta=0.0, proto_ext=0, proto_style=0, proto_mask=0):
        super().__init__()
        self.unet = smp.Unet(encoder, encoder_weights=weights, decoder_channels=(256, 128, 64, 32, 32), classes=1)
        chs = self.unet.encoder.out_channels
        self.stride = stride
        self.mask_feat = nn.Sequential(nn.Conv2d(32 + 2, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, c_mask, 1))
        self.in32 = nn.Conv2d(chs[-1], d, 1)
        self.in16 = nn.Conv2d(chs[-2], d, 1)
        self.lvl = nn.Parameter(torch.zeros(2, d))
        self.fine = fine                     # >0: 高解像度の特徴 (横 4px・縦 32px 刻み) もクエリに見せる。密集した束の本数を数えるため
        if fine:
            self.in_fine = nn.Conv2d(32, d, 1); nn.init.zeros_(self.in_fine.weight); nn.init.zeros_(self.in_fine.bias)
            self.lvl_fine = nn.Parameter(torch.zeros(d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, 0.0, batch_first=True, norm_first=True), n_enc)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, 8, 4 * d, 0.0, batch_first=True, norm_first=True), n_dec)
        self.query = nn.Parameter(torch.randn(n_queries, d) * 0.02)
        self.cls = nn.Linear(d, 1)
        self.emb_x = MLP(d, d, c_mask)       # 行ごとの x 分布用
        self.emb_e = MLP(d, d, c_mask)       # 行ごとの存在判定用
        self.ex_bias = nn.Parameter(torch.tensor(-4.0))
        self.scale = c_mask ** -0.5
        self.refine = refine                 # 1: 各層で予測を出し、その曲線の周辺に注意を寄せ、形を次の層に渡す。初期値では従来と同じ出力
        if refine:
            self.nhead = 8
            self.near = nn.Parameter(torch.zeros(n_dec - 1, self.nhead))      # 曲線の周辺を優先する強さ (0 = 従来どおり全体を見る)
            self.cenc = CurveEnc(d)
            self.inj = nn.Parameter(torch.zeros(n_dec - 1, d))                # 前の層の予測をクエリに足す強さ
            self.dn_base = nn.Parameter(torch.randn(d) * 0.02)                # 崩した正解から作るクエリの共通部分

        self.proto = proto                   # 1: 1 回目の予測の線から見本の目印を作り、同じ目印の画素を優先して予測し直す。初期値では従来と同じ出力
        self.frozen = False
        if proto:
            assert stride == 2 and not refine
            self.p_it, self.p_beta, self.p_s = proto_it, proto_beta, 1.0      # 予測し直しの回数、多数派の鋭さ (0 = 単純な平均)、推論時の強さの倍率
            self.ehead = CtxHead(d, ext=proto_ext, style=[c for c in chs if c][1] if proto_style else 0); self.emb_g = MLP(d, d, 16); nn.init.zeros_(self.emb_g.net[-1].weight); nn.init.zeros_(self.emb_g.net[-1].bias)
            self.w_proto = nn.Parameter(torch.zeros(()))
            self.p_mask = proto_mask             # >0: 縦に広く見る部品の特徴 (この次元数) も、クエリとの内積で線の位置の予測に使う。0 で始める
            if proto_mask: self.mf2 = nn.Sequential(FastGN(8, 64), nn.Conv2d(64, proto_mask, 1)); self.emb_m = MLP(d, d, proto_mask); nn.init.zeros_(self.emb_m.net[-1].weight); nn.init.zeros_(self.emb_m.net[-1].bias)

    NEW = ('ehead.', 'emb_g.', 'w_proto', 'mf2.', 'emb_m.')

    def fast(self, ck=True):
        """結果を変えずに速くする: 畳み込みに合うメモリの並び (NHWC) にする。ck=False: 目印の部品の途中結果を保存する (メモリが増える代わりに速い)"""
        self.cl = True; self.to(memory_format=torch.channels_last)
        if self.proto: self.ehead.ck = ck
        return self

    def f4(self, feats):
        """エンコーダの 1/4 解像度の特徴"""
        return next(f for f in feats if f.shape[1] and f.shape[-2] * 4 == feats[0].shape[-2]) if self.ehead.style is not None else None

    def freeze_base(self):
        """目印に関する部品だけを学習する"""
        self.frozen = True
        for n, p in self.named_parameters(): p.requires_grad_(n.startswith(self.NEW))

    def train(self, mode=True):
        super().train(mode)
        if self.frozen: self.unet.eval()                 # BatchNorm の統計も固定する
        return self

    def apply_proto(self, lx, ex, q, dec, t32, size32, f4=None):
        c = t32.transpose(1, 2).reshape(t32.shape[0], -1, *size32)
        if getattr(self, 'cl', False): c = c.to(memory_format=torch.channels_last)
        E, xf = self.ehead(dec, c, f4, feat=True)             # (B,16,H/2,W)
        Es = Fn.normalize(Fn.avg_pool2d(E.float(), (1, 2)), dim=1)                               # lx と同じ解像度
        lx = lx.float() + torch.einsum('bnc,bchw->bnhw', self.emb_g(q).float(), Es)
        if self.p_mask: lx = lx + torch.einsum('bnc,bchw->bnhw', self.emb_m(q), self.mf2(Fn.avg_pool2d(xf, (1, 2)))).float() * self.p_mask ** -0.5
        lx0 = lx; pe = torch.sigmoid(ex.float())
        for _ in range(self.p_it):
            P = torch.softmax(lx, -1)
            if self.p_beta:                                                                     # 行ごとの目印 R のうち、平均と似ていない行 (別の線に乗り移った所) の重みを下げてから平均し直す
                R = torch.einsum('bnhw,bchw->bnhc', P, Es); p = Fn.normalize((R * pe[..., None]).sum(2), dim=-1); Rn = Fn.normalize(R, dim=-1)
                for _ in range(3): p = Fn.normalize((R * (torch.exp(self.p_beta * (torch.einsum('bnhc,bnc->bnh', Rn, p) - 1)) * pe)[..., None]).sum(2), dim=-1)
            else: p = Fn.normalize(torch.einsum('bnhw,bchw->bnc', P * pe[..., None], Es), dim=-1)  # 各クエリの線に沿った目印の平均
            lx = lx0 + 10.0 * self.p_s * self.w_proto * torch.einsum('bnc,bchw->bnhw', p, Es)
        return lx, E

    def heads(self, q, F):
        lx = torch.einsum('bnc,bchw->bnhw', self.emb_x(q), F) * self.scale
        le = torch.einsum('bnc,bchw->bnhw', self.emb_e(q), F) * self.scale
        ex = torch.logsumexp(le.float(), -1) - math.log(F.shape[-1]) + self.ex_bias
        return {'lx': lx, 'ex': ex, 'cls': self.cls(q).squeeze(-1)}

    @torch.no_grad()
    def guide(self, o):
        """途中の予測 -> (メモリの各位置が曲線の近くか (B,N,S), 代表行の x, 有無)"""
        B, N, h, w = o['lx'].shape; pe = torch.sigmoid(o['ex'])
        c = 16 // self.stride; M16 = []
        for b in range(B):
            P = torch.softmax(o['lx'][b].float(), -1) * pe[b, :, :, None]
            M16.append(Fn.avg_pool2d(P, c) * c)                              # 16px 角の中にある確率 (行平均)
        M16 = torch.stack(M16); M32 = Fn.avg_pool2d(M16, 2) * 2
        near = lambda m: Fn.max_pool2d(m.clamp(0, 1).sqrt(), (3, 3), 1, 1).flatten(2)
        r = (self.cenc.rows(pe.device) // self.stride); ok = r < h; r = r.clamp(max=h - 1)
        x = o['lx'][:, :, r].argmax(-1).float() * self.stride + (self.stride - 1) / 2
        return torch.cat([near(M32), near(M16)], 2), x, pe[:, :, r] * ok

    def decode(self, mem, F, dn=None):
        """各層の予測のリストを返す。dn: dict(x, v (B,D,K), group (D,)) 崩した正解のクエリ"""
        B = mem.shape[0]; q = self.query[None].expand(B, -1, -1); N = q.shape[1]; tm = None
        if dn is not None:
            q = torch.cat([q, self.dn_base + self.cenc(dn['x'], dn['v'])], 1); D = q.shape[1] - N; g = dn['group']
            tm = torch.zeros(N + D, N + D, dtype=torch.bool, device=q.device)
            tm[:N, N:] = True; tm[N:, :N] = True; tm[N:, N:] = g[:, None] != g[None]      # 通常のクエリからは見えない。組どうしも見えない
        outs = []; T = q.shape[1]
        for l, layer in enumerate(self.dec.layers):
            mm = None
            if l:
                M, x, v = self.guide(outs[-1])
                q = q + self.inj[l - 1] * self.cenc(x, v)
                mm = ((10.0 * self.near[l - 1])[None, :, None, None] * M[:, None]).flatten(0, 1)        # (B*heads, T, S)
            q = layer(q, mem, tgt_mask=tm, memory_mask=mm)
            outs.append(self.heads(q, F))
        return outs, N

    def forward(self, img, dn=None):
        """img: (B,3,H,W) uint8 -> dict(lx (B,N,h,w), ex (B,N,h), cls (B,N), heat (B,1,H,W))"""
        x = img.float() / 255.0
        x = (x - 0.5) / 0.25
        if getattr(self, 'cl', False): x = x.to(memory_format=torch.channels_last)
        feats = self.unet.encoder(x)
        dec = self.unet.decoder(feats)                           # (B,32,H,W)
        heat = self.unet.segmentation_head(dec)
        B, _, H, W = dec.shape; full = dec
        if self.stride > 1:
            dec = Fn.avg_pool2d(dec, self.stride)
        h, w = dec.shape[-2:]
        yy = torch.linspace(-1, 1, h, device=dec.device)[None, None, :, None].expand(B, 1, h, w)
        xx = torch.linspace(-1, 1, w, device=dec.device)[None, None, None, :].expand(B, 1, h, w)
        F = self.mask_feat(torch.cat([dec, yy.to(dec.dtype), xx.to(dec.dtype)], 1))   # (B,C,h,w)

        f32, f16 = self.in32(feats[-1]), self.in16(feats[-2])
        h32, w32 = f32.shape[-2:]; h16, w16 = f16.shape[-2:]
        p32 = sine_pos(h32, w32, f32.shape[1], img.device); p16 = sine_pos(h16, w16, f16.shape[1], img.device)
        t32 = f32.flatten(2).transpose(1, 2) + p32 + self.lvl[0]
        t32 = self.enc(t32)
        t16 = f16.flatten(2).transpose(1, 2) + p16 + self.lvl[1]
        mem = torch.cat([t32, t16], 1)
        if self.fine:
            ff = self.in_fine(Fn.avg_pool2d(dec, (16, 2)))            # dec は stride 2 なので、縦 32px・横 4px 刻み
            pf = sine_pos(ff.shape[-2], ff.shape[-1], ff.shape[1], img.device)
            mem = torch.cat([mem, ff.flatten(2).transpose(1, 2) + pf + self.lvl_fine], 1)
        if self.refine:
            outs, N = self.decode(mem, F, dn)
            if self.training:                                                  # 学習時は全層の出力と、崩した正解の分を返す
                return {**{k: v[:, :N] for k, v in outs[-1].items()}, 'heat': heat, 'aux': [{k: v[:, :N] for k, v in o.items()} for o in outs[:-1]],
                        'dn': [{k: v[:, N:] for k, v in o.items()} for o in outs] if dn is not None else None}
            return {**outs[-1], 'heat': heat}
        q = self.dec(self.query[None].expand(B, -1, -1), mem)   # (B,N,d)
        if not self.training and B == 1 and getattr(self, 'prune', 0): q = q[:, torch.sigmoid(self.cls(q)[0, :, 0].float()) > self.prune]      # 推論: 候補にならないクエリの行ごとの分布は計算しない (残りの結果は同じ)

        ex_e, ee = self.emb_x(q), self.emb_e(q)
        lx = torch.einsum('bnc,bchw->bnhw', ex_e, F) * self.scale
        le = torch.einsum('bnc,bchw->bnhw', ee, F) * self.scale
        ex = torch.logsumexp(le.float(), -1) - math.log(w) + self.ex_bias   # (B,N,h) 行ごとの存在 logit
        if self.proto:
            lx, E = self.apply_proto(lx, ex, q, full, t32, (h32, w32), self.f4(feats))
            return {'lx': lx, 'ex': ex, 'cls': self.cls(q).squeeze(-1), 'heat': heat, **({'emb': E} if self.training else {})}
        return {'lx': lx, 'ex': ex, 'cls': self.cls(q).squeeze(-1), 'heat': heat}

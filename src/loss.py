"""クエリと GT 曲線を Hungarian で対応付けて損失を計算する。"""
import torch, torch.nn.functional as Fn
from scipy.optimize import linear_sum_assignment


def gauss_ce(logp, tx, sigma=1.0, k=3):
    """logp: (R, w) 行ごとの log softmax, tx: (R,) 目標 x (ビン単位, 連続値)。1D ガウスのソフトラベルで CE。"""
    w = logp.shape[-1]
    base = torch.round(tx).long()
    offs = torch.arange(-k, k + 1, device=tx.device)
    idx = (base[:, None] + offs[None]).clamp(0, w - 1)
    wt = torch.exp(-0.5 * ((idx.float() - tx[:, None]) / sigma) ** 2)
    wt = wt / wt.sum(1, keepdim=True)
    return -(wt * logp.gather(1, idx)).sum(1)


def compute_loss(out, batch, stride=2, w_cls=1.0, w_x=1.0, w_ex=1.0, w_heat=0.5, w_noobj=0.2):
    lx, ex, cls, heat = out['lx'], out['ex'], out['cls'], out['heat']
    B, N, h, w = lx.shape
    tx_all, neg_all, zm_all = batch['tx'], batch['neg'], batch['zmask']
    logs = {'x': 0.0, 'ex': 0.0, 'cls': 0.0, 'heat': 0.0, 'matched': 0}
    total = 0.0
    for b in range(B):
        g = int(batch['ng'][b])
        tx = tx_all[b, :g, ::stride] / stride             # (g,h) ビン単位
        tx = tx[:, :h]
        neg = neg_all[b, :g, ::stride][:, :h]
        valid = ~torch.isnan(tx)
        logp = Fn.log_softmax(lx[b].float(), -1)          # (N,h,w)
        exb = ex[b]                                       # (N,h)
        clsb = cls[b].float()
        if g > 0:
            with torch.no_grad():
                C = torch.zeros(N, g, device=lx.device)
                for j in range(g):
                    r = valid[j].nonzero().squeeze(1)
                    xb = tx[j, r].round().long().clamp(0, w - 1)
                    nll = -logp[:, r, xb].mean(1)                                    # (N,)
                    lab = torch.cat([torch.ones_like(r, dtype=torch.float32), torch.zeros(int(neg[j].sum()), device=lx.device)])
                    rr = torch.cat([r, neg[j].nonzero().squeeze(1)])
                    bce = Fn.binary_cross_entropy_with_logits(exb[:, rr], lab[None].expand(N, -1), reduction='none').mean(1)
                    C[:, j] = nll + bce - torch.sigmoid(clsb)
                qi, gi = linear_sum_assignment(C.cpu().numpy())
            qi = torch.as_tensor(qi, device=lx.device); gi = torch.as_tensor(gi, device=lx.device)
        else:
            qi = gi = torch.zeros(0, dtype=torch.long, device=lx.device)
        # 対応付いたクエリ: x の CE と存在 BCE
        lx_sum, le_sum = 0.0, 0.0
        for q, j in zip(qi.tolist(), gi.tolist()):
            r = valid[j].nonzero().squeeze(1)
            lx_sum = lx_sum + gauss_ce(logp[q, r], tx[j, r]).mean()
            rr = torch.cat([r, neg[j].nonzero().squeeze(1)])
            lab = torch.cat([torch.ones(len(r), device=lx.device), torch.zeros(len(rr) - len(r), device=lx.device)])
            le_sum = le_sum + Fn.binary_cross_entropy_with_logits(exb[q, rr], lab)
        nm = max(1, len(qi))
        # クラス: 対応付いた = 1, それ以外 = 0。ただし zone 外を指すクエリは無視（未注釈の曲線を罰しない）
        tgt = torch.zeros(N, device=lx.device); tgt[qi] = 1.0
        with torch.no_grad():
            zm = zm_all[b, ::stride, ::stride][:h, :w]
            xa = logp.argmax(-1)                                                # (N,h)
            on = torch.sigmoid(exb.float()) + 1e-3                             # 存在確率で行を重み付け
            inz = zm.gather(1, xa.t()).t().float()                              # (N,h)
            frac = (inz * on).sum(1) / on.sum(1)
            wt = torch.where(frac > 0.5, torch.full_like(frac, w_noobj), torch.zeros_like(frac))
            wt[qi] = 1.0
        l_cls = (Fn.binary_cross_entropy_with_logits(clsb, tgt, reduction='none') * wt).sum() / nm
        # 補助: 全曲線の中心線ヒートマップ (フル解像度, zone 内のみ)
        H, W = heat.shape[-2:]
        ht = torch.zeros(H, W, device=lx.device)
        txf = tx_all[b, :g]
        for j in range(g):
            r = (~torch.isnan(txf[j])).nonzero().squeeze(1)
            xs = txf[j, r]
            for o in (-2, -1, 0, 1, 2):
                xi = (xs.round() + o).long().clamp(0, W - 1)
                val = torch.exp(-0.5 * ((xi.float() - xs) / 1.0) ** 2)
                ht[r, xi] = torch.maximum(ht[r, xi], val)
        zmf = zm_all[b].float()
        lh = Fn.binary_cross_entropy_with_logits(heat[b, 0].float(), ht, pos_weight=torch.tensor(5.0, device=lx.device), reduction='none')
        l_heat = (lh * zmf).sum() / zmf.sum().clamp(min=1)
        lb = w_cls * l_cls + w_x * lx_sum / nm + w_ex * le_sum / nm + w_heat * l_heat
        total = total + lb
        logs['x'] += float(lx_sum.detach() / nm) if len(qi) else 0.0; logs['ex'] += float(le_sum.detach() / nm) if len(qi) else 0.0
        logs['cls'] += float(l_cls.detach()); logs['heat'] += float(l_heat.detach())
        logs['matched'] += len(qi)
    for k in ('x', 'ex', 'cls', 'heat'):
        logs[k] /= B
    return total / B, logs


# ---- 途中の層と、崩した正解 (denoising) の損失 ----
def _targets(batch, b, stride, h):
    g = int(batch['ng'][b]); tx = (batch['tx'][b, :g, ::stride] / stride)[:, :h]
    return tx, ~torch.isnan(tx), batch['neg'][b, :g, ::stride][:, :h]


def _pair_cost(logp, ex, tx, valid, neg):
    """全クエリ x 全曲線の (x の誤差, 存在の誤差)。compute_loss の対応付けと同じ定義をまとめて計算する。"""
    h, w = logp.shape[1:]
    xb = torch.nan_to_num(tx, nan=0.0).round().long().clamp(0, w - 1)                   # (g,h)
    pk = logp[:, torch.arange(h, device=logp.device)[None], xb]                         # (N,g,h)
    nll = -(pk * valid).sum(-1) / valid.sum(-1).clamp(min=1)
    v, n = valid.float(), neg.float(); sp, sn = Fn.softplus(-ex.float()), Fn.softplus(ex.float())
    return nll, (sp @ v.t() + sn @ n.t()) / (v.sum(1) + n.sum(1)).clamp(min=1)


W_ARC = 0.0      # 0: 1 行 = 1 票。正の値: 行の重みを、その行が受け持つ線の長さ (縦 1 行分 = 1) に合わせ、この値で頭打ちにする (採点は線の長さ 1px = 1 票)


def arc_weight(tx, valid, cap):
    """tx (M,h): stride 単位の x。横に大きく動く行ほど重くする。隣が無い行は 1。"""
    d = torch.sqrt(1 + (tx[:, 1:] - tx[:, :-1]) ** 2); d = torch.where(valid[:, 1:] & valid[:, :-1], d, torch.ones_like(d))
    w = torch.ones_like(tx); w[:, 1:-1] = (d[:, 1:] + d[:, :-1]) / 2; w[:, 0] = d[:, 0]; w[:, -1] = d[:, -1]
    return w.clamp(1, cap) * valid


def _matched_loss(logp, ex, tx, valid, neg):
    """logp (M,h,w), ex (M,h) と、対応する正解 (M,h) -> (x の CE, 存在の BCE) の平均"""
    m, r = valid.nonzero(as_tuple=True); ce = gauss_ce(logp[m, r], tx[m, r]); w = arc_weight(tx, valid, W_ARC) if W_ARC > 0 else valid.float()
    lx = torch.zeros(len(logp), device=logp.device).index_add(0, m, ce * w[m, r]) / w.sum(1).clamp(min=1)
    n = (valid | neg).float(); be = Fn.binary_cross_entropy_with_logits(ex.float(), valid.float(), reduction='none')
    return lx.mean(), ((be * n).sum(1) / n.sum(1).clamp(min=1)).mean()


def heat_loss(heat, batch):
    """compute_loss の中心線ヒートマップ損失と同じ値を、まとめて計算する。"""
    B, _, H, W = heat.shape; total = 0.0
    for b in range(B):
        t = batch['tx'][b, :int(batch['ng'][b])]; j, r = (~torch.isnan(t)).nonzero(as_tuple=True); xs = t[j, r]; ht = torch.zeros(H * W, device=heat.device)
        for o in (-2, -1, 0, 1, 2):
            xi = (xs.round() + o).long().clamp(0, W - 1); ht.scatter_reduce_(0, r * W + xi, torch.exp(-0.5 * (xi.float() - xs) ** 2), 'amax')
        zm = batch['zmask'][b].float(); lh = Fn.binary_cross_entropy_with_logits(heat[b, 0].float(), ht.view(H, W), pos_weight=torch.tensor(5.0, device=heat.device), reduction='none')
        total = total + (lh * zm).sum() / zm.sum().clamp(min=1)
    return total / B


def fast_loss(out, batch, stride=2, w_heat=0.5):
    """compute_loss と同じ値 (高速版)"""
    logs = {}; l = layer_loss(out, batch, stride, logs=logs); h = heat_loss(out['heat'], batch); logs['heat'] = float(h.detach())
    return l + w_heat * h, logs


def layer_loss(out, batch, stride=2, w_noobj=0.2, logs=None):
    """途中の層の損失。最終層と同じく、層ごとに対応付けをやり直す。"""
    total = 0.0; B = out['lx'].shape[0]
    for b in range(B):
        h, w = out['lx'].shape[-2:]; tx, valid, neg = _targets(batch, b, stride, h); cls, ex = out['cls'][b].float(), out['ex'][b]
        N = len(cls); tgt = torch.zeros(N, device=cls.device)
        with torch.no_grad():
            logp = torch.log_softmax(out['lx'][b].float(), -1); nll, bce = _pair_cost(logp, ex, tx, valid, neg)
            qi, gi = linear_sum_assignment((nll + bce - torch.sigmoid(cls)[:, None]).cpu().numpy())
            qi, gi = torch.as_tensor(qi, device=cls.device), torch.as_tensor(gi, device=cls.device); tgt[qi] = 1.0
            zm = batch['zmask'][b, ::stride, ::stride][:h, :w]; on = torch.sigmoid(ex.float()) + 1e-3
            frac = (zm.gather(1, logp.argmax(-1).t()).t().float() * on).sum(1) / on.sum(1)
            wt = torch.where(frac > 0.5, torch.full_like(frac, w_noobj), torch.zeros_like(frac)); wt[qi] = 1.0
            del logp
        lc = (Fn.binary_cross_entropy_with_logits(cls, tgt, reduction='none') * wt).sum() / max(1, len(qi))
        if logs is not None:
            logs['cls'] = logs.get('cls', 0) + float(lc.detach()) / B; logs['matched'] = logs.get('matched', 0) + len(qi); logs.setdefault('x', 0.0); logs.setdefault('ex', 0.0)
        if len(qi):
            lx, le = _matched_loss(torch.log_softmax(out['lx'][b, qi].float(), -1), ex[qi], tx[gi], valid[gi], neg[gi]); lc = lc + lx + le
            if logs is not None: logs['x'] += float(lx.detach()) / B; logs['ex'] += float(le.detach()) / B
        total = total + lc
    return total / B


def make_dn(batch, rows, max_q=60, stride=2):
    """正解を崩したクエリを作る (bs=1 専用)。正例: 数 px のずれ + 一部区間を別の曲線へ差し替え。負例: 10-40px ずらした、曲線の無い位置。"""
    g = int(batch['ng'][0]); tx = batch['tx'][0, :g]; dev = tx.device
    if g == 0: return None
    H = tx.shape[1]; G = max(1, min(4, max_q // (2 * g))); X, V, gi, pos, grp, wt = [], [], [], [], [], []
    yy = torch.linspace(0, 1, H, device=dev)[None]
    for k in range(G):
        sel = torch.randperm(g, device=dev)[:max_q // 2]; t = tx[sel]; n = len(sel)
        wav = lambda a: a * torch.rand(n, 1, device=dev) * torch.sin(2 * torch.pi * (yy * (1 + 5 * torch.rand(n, 1, device=dev)) + torch.rand(n, 1, device=dev)))
        p = t + (torch.rand(n, 1, device=dev) * 2 - 1) * 5 + wav(5.0)
        if g > 1:
            for i in range(n):
                if torch.rand(()) < 0.4:                                                # 途中から隣の曲線に乗り移った予測をまねる
                    a = int(torch.randint(0, H - 200, ())); b = min(H, a + int(torch.randint(160, H // 2, ()))); o = tx[int(torch.randint(0, g, ()))][a:b]
                    p[i, a:b] = torch.where(torch.isnan(o) | torch.isnan(p[i, a:b]), p[i, a:b], o)
        off = (10 + 30 * torch.rand(n, 1, device=dev)) * torch.where(torch.rand(n, 1, device=dev) < 0.5, -1.0, 1.0); q = t + off + wav(5.0)
        d = (q[:, None, ::16] - tx[None, :, ::16]).abs(); same = ((d <= 6).float().sum(-1) / (~torch.isnan(q[:, ::16])).sum(-1).clamp(min=1)[:, None]).amax(1) > 0.3
        for x, isp in ((p, True), (q, False)):
            v = ~torch.isnan(x); drop = torch.rand(n, len(rows), device=dev) < 0.1
            X.append(torch.nan_to_num(x, nan=0.0)[:, rows]); V.append((v[:, rows] & ~drop).float()); gi.append(sel); grp.append(torch.full((n,), k, device=dev))
            pos.append(torch.full((n,), isp, device=dev)); wt.append(torch.ones(n, device=dev) if isp else (~same).float())
    return {'x': torch.cat(X)[None], 'v': torch.cat(V)[None], 'group': torch.cat(grp), 'gi': torch.cat(gi), 'pos': torch.cat(pos), 'wt': torch.cat(wt)}


def dn_loss(out, dn, batch, stride=2):
    """崩した正解のクエリは、どの曲線に戻すかが決まっているので対応付けは不要。負例は「曲線ではない」と答えさせる。"""
    h = out['lx'].shape[2]; tx, valid, neg = _targets(batch, 0, stride, h); p = dn['pos']; gi = dn['gi'][p]
    lx, le = _matched_loss(torch.log_softmax(out['lx'][0, p].float(), -1), out['ex'][0, p], tx[gi], valid[gi], neg[gi])
    lc = (Fn.binary_cross_entropy_with_logits(out['cls'][0].float(), p.float(), reduction='none') * dn['wt']).sum() / dn['wt'].sum().clamp(min=1)
    return lx + le + lc

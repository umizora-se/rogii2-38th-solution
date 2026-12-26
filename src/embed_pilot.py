"""「曲線ごとの目印 (埋め込み)」方式の見込みを確かめる小試験。学習済みモデルの特徴は固定し、目印を出す小さな部品だけを学習する。
測るもの: 近く (3〜12px) に別の曲線がある点で、自分の曲線を正しく選べる割合 (b12 の 315 坑井側、位置は正解を使うので目印方式に有利な条件)。
比べる相手: 今のクエリ方式が、同じ点で自分の曲線を追えている割合。目印方式が明確に上回らなければ、この方向は打ち切る。
usage: python3 src/embed_pilot.py --out runs/embed_pilot [--steps 8000] [--mem_frac 0.45]"""
import os, sys, json, math, time, argparse, random, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint
from data import well_list, load_target, WindowDataset
from tiffwin import TiffRows
from model import CurveNet, sine_pos


class Head(nn.Module):
    def __init__(self, d=256, c=64, e=16):
        super().__init__()
        self.hi = nn.Conv2d(32, c, (3, 5), stride=(2, 1), padding=(1, 2)); self.ctx = nn.Conv2d(d, c, 1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=(k, 1), dilation=(k, 1))) for k in (1, 2, 4, 8, 16)])
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, e, 1))

    def forward(self, dec, t32):
        x = self.hi(dec); x = x + Fn.interpolate(self.ctx(t32), size=x.shape[-2:], mode='bilinear', align_corners=False)
        for b in self.blocks: x = x + (checkpoint(b, x, use_reentrant=False) if self.training and x.requires_grad else b(x))
        return self.out(x)                                                            # (B,e,H/2,W)


@torch.no_grad()
def backbone(m, img):
    x = (img.float() / 255 - 0.5) / 0.25; f = m.unet.encoder(x); dec = m.unet.decoder(f); a = m.in32(f[-1]); h, w = a.shape[-2:]
    t = m.enc(a.flatten(2).transpose(1, 2) + sine_pos(h, w, a.shape[1], img.device) + m.lvl[0])
    return dec, t.transpose(1, 2).reshape(a.shape)


def sample(emb, r, x):
    """r: 行 (1/2 解像度の番号), x: 画像の x (小数可) -> 正規化した埋め込み (P,e)"""
    W = emb.shape[-1]; x = x.clamp(0, W - 1.001); a = x.floor().long(); f = (x - a)[None]
    return Fn.normalize((emb[:, r, a] * (1 - f) + emb[:, r, a + 1] * f).float(), dim=0).T


def gaps(tx):
    """tx (g,h) -> 各点で一番近い別の曲線までの距離"""
    d = (tx[:, None] - tx[None]).abs(); d[torch.arange(len(tx)), torch.arange(len(tx))] = float('inf')
    return torch.nan_to_num(d, nan=float('inf')).amin(1)


def loss_fn(emb, tx, n=48):
    g = len(tx); gp = gaps(tx); ok = torch.isfinite(tx) & (gp > 2); R, K = [], []
    for k in range(g):
        a = ok[k].nonzero()[:, 0]; b = (ok[k] & (gp[k] < 12)).nonzero()[:, 0]
        if len(a) < 20: continue
        p = a[torch.randint(len(a), (n // 2 if len(b) >= 10 else n,), device=a.device)]
        if len(b) >= 10: p = torch.cat([p, b[torch.randint(len(b), (n - n // 2,), device=a.device)]])
        R.append(p[torch.randperm(n, device=p.device)]); K.append(k)
    if len(K) < 2: return None
    r = torch.stack(R); k = torch.tensor(K, device=tx.device)[:, None].expand_as(r); x = tx[k, r] + torch.randn_like(tx[k, r]) * 0.7
    e = sample(emb, r.flatten(), x.flatten()).reshape(len(K), n, -1); A, B = e[:, :n // 2], e[:, n // 2:]; y = torch.arange(len(K), device=tx.device)[:, None].expand(-1, n // 2).flatten()
    return sum(Fn.cross_entropy(q.flatten(0, 1) @ Fn.normalize(p.mean(1), dim=-1).T / 0.1, y) for p, q in ((A, B), (B, A))) / 2


def val_windows(n_wells, per, seed=0):
    val = set(pd.read_csv('runs/cnxt_w1536_ftlong/val_pred.csv', dtype=str, usecols=['id']).id); rng = np.random.default_rng(seed); wl = [w for w in well_list(['b12']) if w[0] not in val]; rng.shuffle(wl); out = []; nw = 0
    for wid, _, ip, tp in wl:
        if nw >= n_wells: break
        rd = TiffRows(ip); curves, zone = load_target(tp); ok = []
        if 1 and rd.W <= 1800:
            for y0 in range(0, rd.H - 1600, 1600):
                T = []
                for c0, X in curves:
                    a, b = max(c0, y0), min(c0 + len(X), y0 + 1600)
                    if b - a < 200: continue
                    t = np.full(1600, np.nan, np.float32); xs = X[a - c0:b - c0].astype(np.float32); t[a - y0:b - y0] = np.where(xs >= 0, xs / 4, np.nan); T.append(t[::2])
                if len(T) >= 3: ok.append((y0, np.stack(T)))
        if ok:
            nw += 1
            for j in rng.choice(len(ok), min(per, len(ok)), replace=False):
                im = rd.read(ok[j][0], ok[j][0] + 1600); w = im.shape[1]; pad = np.full((1600, (w + 31) // 32 * 32, 3), 255, np.uint8); pad[:, :w] = im; out.append((wid, pad, np.clip(ok[j][1], 0, w - 1)))
        rd.close()
    return out


@torch.no_grad()
def evaluate(m, head, wins, dev, base):
    """base=True: クエリ方式の成績も測る。戻り値: 窓ごとの正解数の表"""
    rows = []
    for wid, im, T in wins:
        img = torch.from_numpy(im).permute(2, 0, 1)[None].to(dev); tx = torch.from_numpy(T).to(dev); gp = gaps(tx); fin = torch.isfinite(tx); hard = fin & (gp > 2.5) & (gp <= 12); n = int(hard.sum())
        if n < 50: continue
        with torch.autocast('cuda', torch.bfloat16, enabled=dev == 'cuda'):
            dec, t32 = backbone(m, img); emb = head(dec, t32)[0]; o = m(img) if base else None
        P = []
        for k in range(len(tx)):                                                      # 見本は、その曲線が孤立している行から作る (なければ全行)
            s = (fin[k] & (gp[k] > 12)).nonzero()[:, 0]; s = s if len(s) >= 20 else fin[k].nonzero()[:, 0]; P.append(Fn.normalize(sample(emb, s, tx[k, s]).mean(0), dim=0) if len(s) else torch.zeros(emb.shape[0], device=dev))
        P = torch.stack(P); k, r = hard.nonzero(as_tuple=True); s = sample(emb, r, tx[k, r]) @ P.T
        near = ((tx[:, r] - tx[k, r][None]).abs() <= 12).T                            # 近くを通る曲線だけを候補にする
        rec = dict(id=wid, ncur=len(tx), n=n, emb=int((s.masked_fill(~near, -9).argmax(1) == k).sum()), chance=float((1 / near.sum(1)).sum()))
        if base:
            X = o['lx'][0].float().argmax(-1) * 2 + 0.5; ex = torch.sigmoid(o['ex'][0]) > 0.5; c = torch.sigmoid(o['cls'][0]) > 0.5; X = X[c]; ex = ex[c]
            hit = ((X[None] - tx[:, None]).abs() <= 4) & ex[None]; h = hit.sum(-1).float(); F = (2 * h / (ex.sum(-1)[None] + fin.sum(-1)[:, None]).clamp(min=1)).cpu().numpy()
            i, j = linear_sum_assignment(-F); q = torch.full((len(tx),), -1, device=dev)
            for a, b in zip(i, j):
                if F[a, b] >= 0.5: q[a] = int(b)
            m1 = q[k] >= 0; xq = X[q[k].clamp(min=0), r] if len(X) else torch.zeros_like(tx[k, r]); dd = torch.nan_to_num((tx[:, r] - xq[None]).abs(), nan=1e9); good = m1 & (dd.argmin(0) == k) & (dd.amin(0) <= 4)
            rec.update(query=int(good.sum()), n_matched=int(m1.sum()), emb_on_missed=int(((s.masked_fill(~near, -9).argmax(1) == k) & ~m1).sum()), emb_on_matched=int(((s.masked_fill(~near, -9).argmax(1) == k) & m1).sum()))
        rows.append(rec)
    return pd.DataFrame(rows)


def report(d, tag):
    s = d.sum(numeric_only=True); t = f"{tag} windows {len(d)} points {int(s.n)} chance {s.chance / s.n:.3f} emb {s.emb / s.n:.3f}"
    if 'query' in d: t += f" query {s['query'] / s.n:.3f} | matched curves: emb {s.emb_on_matched / s.n_matched:.3f} query {s['query'] / s.n_matched:.3f} | missed curves: share {1 - s.n_matched / s.n:.3f} emb {s.emb_on_missed / max(1, s.n - s.n_matched):.3f}"
    print(t, flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--out', required=True); a.add_argument('--src', default='runs/cnxt_w1536_ftlong'); a.add_argument('--steps', type=int, default=8000); a.add_argument('--lr', type=float, default=1e-3); a.add_argument('--mem_frac', type=float, default=0.45); a.add_argument('--W', type=int, default=1536)
    a.add_argument('--val_wells', type=int, default=120); a.add_argument('--every', type=int, default=2000); a.add_argument('--workers', type=int, default=5); a.add_argument('--cpu', action='store_true'); A = a.parse_args(); os.makedirs(A.out, exist_ok=True); dev = 'cpu' if A.cpu else 'cuda'; torch.manual_seed(0)
    if dev == 'cuda': torch.cuda.set_per_process_memory_fraction(A.mem_frac)
    cfg = json.load(open(f'{A.src}/args.json')); m = CurveNet(cfg['enc'], None, n_queries=cfg['queries'], stride=2, fine=cfg.get('fine', 0), refine=cfg.get('refine', 0)); m.load_state_dict(torch.load(f'{A.src}/best.pt', map_location='cpu', weights_only=False)['model']); m.eval().to(dev).requires_grad_(False)
    head = Head().to(dev); opt = torch.optim.AdamW(head.parameters(), lr=A.lr, weight_decay=0.01); t0 = time.time(); wins = val_windows(A.val_wells, 2); print('val windows', len(wins), round(time.time() - t0), 's', flush=True)
    d = evaluate(m, head, wins, dev, True); report(d, 'step 0')
    ds = WindowDataset(well_list([f'b{k:02d}' for k in range(1, 12)]), 1600, A.W, length=A.steps * 2, aug=True, seed=5, crowd=0.8); dl = torch.utils.data.DataLoader(ds, 1, num_workers=A.workers, persistent_workers=False); step = 0; ag = []; t0 = time.time()
    for b in dl:
        g = int(b['ng'][0])
        if g < 2: continue
        tx = b['tx'][0, :g, ::2].to(dev)
        with torch.autocast('cuda', torch.bfloat16, enabled=dev == 'cuda'): emb = head(*backbone(m, b['img'].to(dev)))[0]
        l = loss_fn(emb, tx)
        if l is None: continue
        for p in opt.param_groups: p['lr'] = A.lr * min(1, (step + 1) / 200) * (0.5 + 0.5 * math.cos(math.pi * min(1, step / A.steps)))
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); step += 1; ag.append(float(l.detach()))
        if step % 200 == 0: print(f'step {step} loss {np.mean(ag):.4f} {(time.time() - t0) / step:.3f}s/it' + (f' peak {torch.cuda.max_memory_reserved() / 1e9:.1f}GB' if dev == 'cuda' else ''), flush=True); ag = []
        if step % A.every == 0 or step == A.steps:
            d = evaluate(m, head, wins, dev, True); report(d, f'EVAL step {step}'); d.to_csv(f'{A.out}/eval_{step}.csv', index=False); torch.save(head.state_dict(), f'{A.out}/head.pt')
        if step >= A.steps: break
    print('PILOT DONE', flush=True)

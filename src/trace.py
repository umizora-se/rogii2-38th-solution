"""融合後の線の位置を直すモデル。線に沿ってまっすぐ切り出した帯 (左右 64px、原寸) を見て、行ごとに「本当の線はどこか」を 128 区間の分布で出す。
教材は、学習用の坑井で実際に起きた誤り (隣の線への乗り移りなど)。eda/trace_data.py が作る。
usage: python3 src/trace.py train OUT [--steps N]   /   python3 src/trace.py eval OUT part"""
import os, sys, time, argparse, ctypes, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(ROOT, q) for q in ('src', 'data', 'eda')]
from tiffwin import TiffRows
HW, NC = 64, 10
dec = lambda a: np.where(a == -32768, np.nan, a.astype(np.float32) / 4)


def center(g):
    f = np.flatnonzero(np.isfinite(g)); return np.round(np.interp(np.arange(800), f, g[f])).astype(np.int32)


def strips(im, C, own, sup, oth):
    """im (1600,W,3) uint8。C (n,800) 帯の中心。own (n,800) 線のある行。sup: 帯ごとの [(x の配列, 重み)] (メンバーの線)。oth: 同じく、ほかの線。戻り値 (n,10,800,128) uint8"""
    if im.shape[0] < 1600: im = np.concatenate([im, np.full((1600 - im.shape[0], im.shape[1], 3), 255, np.uint8)])
    W = im.shape[1]; n = len(C); S = np.zeros((n, NC, 800, 2 * HW), np.uint8); off = np.arange(-HW, HW); r = np.arange(800)[:, None]; ri = np.arange(800)
    for k in range(n):
        X = C[k][:, None] + off; inb = (X >= 0) & (X < W); Xc = np.clip(X, 0, W - 1)
        for h in (0, 1): P = im[2 * r + h, Xc]; P[~inb] = 255; S[k, 3 * h:3 * h + 3] = P.transpose(2, 0, 1)
        S[k, 6, own[k], HW - 1:HW + 2] = 255; S[k, 9] = inb * 255
        for ch, L in ((7, sup[k]), (8, oth[k])):
            A = np.zeros((800, 2 * HW + 2), np.float32)
            for x, w in L:
                d = x - C[k] + HW; ok = np.isfinite(d) & (d >= 0) & (d <= 2 * HW - 1); q = np.round(d[ok]).astype(int); t = ri[ok]
                for o in (0, 1, 2):
                    if ch == 7: A[t, q + o] += w
                    else: A[t, q + o] = np.maximum(A[t, q + o], w)
            S[k, ch] = (A[:, 1:-1].clip(0, 1) * 255).astype(np.uint8)
    return S


class Data:
    def __init__(s, parts, d=None):
        d = d or os.environ.get('TRACE', f'{ROOT}/runs/trace'); s.A = {q: [np.load(f'{d}/{q}_{n}.npy', mmap_mode='r') for n in ('base', 'mem', 'gt')] for q in parts}; T = []
        for q in parts: t = pd.read_pickle(f'{d}/{q}.pkl'); t['row'] = np.arange(len(t)); T.append(t)
        s.t = pd.concat(T, ignore_index=True)


class DS(torch.utils.data.Dataset):
    def __init__(s, D, length=0, nw=4, kmax=5, seed=0, pred=False, wells=0):
        s.A, s.pred, s.nw, s.kmax, s.seed = D.A, pred, nw, kmax, seed; t = D.t
        if wells: u = np.unique(t.id.values); t = t[t.id.isin(set(np.random.default_rng(0).permutation(u)[:wells]))].reset_index(drop=True)
        s.part, s.row, s.vote, s.y0 = t.part.values, t.row.values, t.vote.to_numpy(np.float32), t.y0.values; s.use = t.dice.values >= (.5 if pred else .3); s.err = np.where(s.use, 1 - t['cov'].values, 0); w = t.groupby(['id', 'wi'], sort=False).ngroup().values
        s.a = np.flatnonzero(np.r_[True, w[1:] != w[:-1]]); s.b = np.r_[s.a[1:], len(t)]; nu = np.add.reduceat(s.use.astype(int), s.a); s.hard = .1 + np.minimum(np.maximum.reduceat(s.err, s.a), .5); s.paths = t.path.values; s.t = t
        good = np.flatnonzero(nu > 0); wid = t.id.values[s.a[good]]; _, inv = np.unique(wid, return_inverse=True); s.win = [good[inv == j] for j in range(inv.max() + 1)]; s.mean_hard = np.mean([s.hard[x].mean() for x in s.win]); s.pw = np.array([min(len(x), 60) * s.hard[x].mean() for x in s.win]); s.pw /= s.pw.sum(); s.L = length
        if pred: s.items = [x[q:q + 8] for x in s.win for q in range(0, len(x), 8)]
    def __len__(s): return len(s.items) if s.pred else s.L
    def __getitem__(s, n):
        rng = np.random.default_rng((s.seed, n))
        while True:
            if s.pred: ws = s.items[n]
            else: x = s.win[rng.choice(len(s.win), p=s.pw)]; h = s.hard[x]; ws = rng.choice(x, min(len(x), s.nw), replace=False, p=h / h.sum())
            try: rd = TiffRows(s.paths[s.a[ws[0]]]); break
            except Exception:
                if s.pred: raise
        out = []
        for w in ws:
            a, b = s.a[w], s.b[w]; q = s.part[a]; B_, M_, G_ = s.A[q]; R = s.row[a:b]; base = dec(B_[R[0]:R[-1] + 1]); ks = np.flatnonzero(s.use[a:b])
            if not s.pred and len(ks) > s.kmax: ks = rng.choice(ks, s.kmax, replace=False, p=(.1 + s.err[a + ks]) / (.1 + s.err[a + ks]).sum())
            im = rd.read(int(s.y0[a]), int(s.y0[a]) + 1600); W = im.shape[1]; mem = dec(M_[R[0]:R[-1] + 1]); gt = dec(G_[R[0]:R[-1] + 1]); v = s.vote[a:b]; nm = mem.shape[1]; lw = 1.0
            if not s.pred:
                lw = s.mean_hard / s.hard[w]
                if rng.random() < .5: im = im[:, ::-1]; base, mem, gt = W - 1 - base, W - 1 - mem, W - 1 - gt
                if rng.random() < .3:
                    if im.shape[0] < 1600: im = np.concatenate([im, np.full((1600 - im.shape[0], W, 3), 255, np.uint8)])
                    im = im[::-1]; base, mem, gt = base[:, ::-1], mem[:, :, ::-1], gt[:, ::-1]
                if rng.random() < .3: im = im[:, :, rng.permutation(3)]
                if rng.random() < .3: im = (255 - (255 - im.astype(np.float32)) * rng.uniform(.6, 1.0)).astype(np.uint8)
            C, own, sup, oth, g0 = [], [], [], [], []
            for k in ks:
                g = base[k]
                if not s.pred and rng.random() < .4:                                        # 代表の線の代わりに、メンバーのどれかの線を土台にする
                    c = [m for m in range(nm) if np.isfinite(mem[k, m]).sum() >= 20]
                    if c: g = mem[k, rng.choice(c)]
                C.append(center(g)); own.append(np.isfinite(g)); g0.append(g); sup.append([(mem[k, m], 1 / nm) for m in range(nm)]); oth.append([(base[j], v[j]) for j in range(b - a) if j != k])
            if not len(ks): continue
            C = np.stack(C); out.append((strips(np.ascontiguousarray(im), C, np.stack(own), sup, oth), np.stack([gt[k] - C[j] for j, k in enumerate(ks)]).astype(np.float32), gt[ks].astype(np.float32), C, np.stack(g0).astype(np.float32), np.full(len(ks), lw, np.float32), a + ks))
        rd.close(); return out


def collate(B):
    W = [w for b in B for w in b]; return [torch.from_numpy(np.concatenate([w[j] for w in W])) for j in range(7)]


class Net(nn.Module):
    def __init__(s, enc='resnet34'):
        super().__init__(); import segmentation_models_pytorch as smp
        s.u = smp.Unet(enc, encoder_weights='imagenet', in_channels=NC, classes=24, decoder_channels=(256, 128, 64, 48, 32)); s.x = nn.Conv2d(24, 1, 1); s.e = nn.Sequential(nn.Conv1d(48, 48, 9, 1, 4), nn.GELU(), nn.Conv1d(48, 1, 1))
    def forward(s, S):
        x = S.float().div_(127.5).sub_(1).to(memory_format=torch.channels_last); f = s.u(x); return s.x(f)[:, 0], s.e(torch.cat([f.mean(3), f.amax(3)], 1))[:, 0]


def arc(g):
    """行ごとの線の長さ (上限 60px)"""
    d = torch.nan_to_num(torch.hypot(g[:, 1:] - g[:, :-1], torch.full_like(g[:, 1:], 2.0)), nan=0.0); w = Fn.pad(d / 2, (0, 1)) + Fn.pad(d / 2, (1, 0)); return torch.where(torch.isfinite(g), w.clamp(1, 60), 0.0)


def loss_fn(lx, le, off, gt, own, lw):
    t = off + HW; ok = torch.isfinite(t) & (t >= 0) & (t <= 2 * HW - 1); w = arc(gt) * ok; b = torch.arange(2 * HW, device=t.device).float(); q = torch.exp(-.5 * ((b - torch.nan_to_num(t)[..., None]) / 1.5) ** 2); q = q / q.sum(-1, keepdim=True).clamp_min(1e-6)
    ce = -(q * Fn.log_softmax(lx.float(), -1)).sum(-1); lx_ = ((ce * w).sum(1) / w.sum(1).clamp_min(1) * lw).mean(); e = Fn.binary_cross_entropy_with_logits(le.float(), ok.float(), reduction='none'); return lx_, ((e * own).sum(1) / own.sum(1).clamp_min(1) * lw).mean()


_L = None
def decode(P, C, own, lam=1.0, stay=0.1, tol=3):
    """P (n,800,128) 行ごとの分布。線の長さで測った当たりの見込みが最大になる道筋 (横に飛ぶと、その長さだけ損)。stay: 今の位置に留まる時のおまけ"""
    global _L
    if _L is None: _L = ctypes.CDLL(f'{ROOT}/src/c/tracedp.so')
    n = len(P); c = np.cumsum(np.pad(P, ((0, 0), (0, 0), (tol + 1, tol))), -1, dtype=np.float32); Q = np.ascontiguousarray(c[..., 2 * tol + 1:] - c[..., :-(2 * tol + 1)], np.float32); out = np.empty((n, 800), np.int32); f = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t)); C = np.ascontiguousarray(C, np.int32); own = np.ascontiguousarray(own, np.uint8)
    _L.tracedp(n, f(Q, ctypes.c_float), f(C, ctypes.c_int), f(own, ctypes.c_ubyte), ctypes.c_float(lam), ctypes.c_float(stay), f(out, ctypes.c_int)); return out - HW, Q


def predict(net, S, dev, tta=True):
    with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
        a = net(S)[0].float()
        p = a.softmax(-1)
        if tta: T = S.flip(3); b = net(T)[0].float().softmax(-1).flip(2); p = (p + b) / 2
    return p.cpu().numpy()


def evaluate(net, ds, dev, bs=8, workers=4, grid=((1.0, .0), (.5, .0), (2.0, .0), (1.0, .02), (1.0, .1)), tta=False, limit=0):
    from fuse_geom import gdice
    net.eval(); R = {g: [] for g in grid}; base = []; idx = []
    for nb, (S, off, gt, C, g0, lw, ix) in enumerate(torch.utils.data.DataLoader(ds, bs, num_workers=workers, collate_fn=collate)):
        P = np.concatenate([predict(net, S[i:i + 32].to(dev), dev, tta) for i in range(0, len(S), 32)]); C, g0, gt = C.numpy(), g0.numpy(), gt.numpy(); own = np.isfinite(g0); base += [gdice(g0[k], gt[k], 4.0, True) for k in range(len(P))]; idx += ix.tolist()
        for g in grid:
            o, _ = decode(P, C, own, *g); new = np.where(own, np.where(o == 0, g0, C + o), np.nan); R[g] += [base[len(base) - len(P) + k] if (o[k] == 0).all() else gdice(new[k], gt[k], 4.0, True) for k in range(len(P))]
        if limit and len(base) >= limit: break
    net.train(); return np.array(idx), np.array(base), {g: np.array(v) for g, v in R.items()}


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('mode'); a.add_argument('out'); a.add_argument('part', nargs='?', default='b12'); a.add_argument('--steps', type=int, default=20000); a.add_argument('--bs', type=int, default=4); a.add_argument('--lr', type=float, default=5e-4); a.add_argument('--workers', type=int, default=7); a.add_argument('--every', type=int, default=2000)
    a.add_argument('--parts', default='b02,b03,b04,b05,b06,b07,b08,b09,b10,b11'); a.add_argument('--enc', default='resnet34'); a.add_argument('--mem', type=float, default=.35); a.add_argument('--wells', type=int, default=0); a.add_argument('--compile', type=int, default=1); a.add_argument('--val_wells', type=int, default=80); a.add_argument('--K', type=int, default=64); a.add_argument('--init', default=''); a = a.parse_args(); os.makedirs(a.out, exist_ok=True); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda': torch.cuda.set_per_process_memory_fraction(a.mem)
    torch.backends.cudnn.benchmark = True; net = Net(a.enc).to(dev).to(memory_format=torch.channels_last)
    if a.init: net.load_state_dict(torch.load(a.init, map_location=dev)); print('init', a.init, flush=True)
    def show(i, b, R, t):
        kd = None; return f'{len(b)} 本 今 {b.mean():.4f} → ' + ' '.join(f'{g[0]:g}/{g[1]:g}:{v.mean() - b.mean():+.4f}' for g, v in R.items()) + f' (se {max(v.std() for v in [x - b for x in R.values()]) / len(b) ** .5:.4f})'
    if a.mode == 'eval':
        net.load_state_dict(torch.load(f'{a.out}/last.pt', map_location=dev)); ds = DS(Data([a.part]), pred=True, wells=a.wells); i, b, R = evaluate(net, ds, dev, tta=True, workers=a.workers, grid=[(l, s) for l in (.5, 1., 2.) for s in (0., .05, .1, .2, .3)]); print(a.part, show(i, b, R, ds.t)); pd.to_pickle((ds.t.iloc[i][['id', 'wi', 'k', 'vote', 'part']], b, R), f'{a.out}/eval_{a.part}.pkl'); sys.exit()
    vals = {q: DS(Data([q]), pred=True, wells=a.val_wells) for q in ('b01', 'b12') if os.path.exists(f'{os.environ.get("TRACE", ROOT + "/runs/trace")}/{q}.pkl')}; tr = DS(Data(a.parts.split(',')), length=a.steps * a.bs, seed=int(time.time()) % 10000)
    print('train 窓', len(tr.a), '坑井', len(tr.win), '検証', {k: len(v) for k, v in vals.items()}, 'params %.1fM' % (sum(p.numel() for p in net.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps, pct_start=.05); f = torch.compile(net) if a.compile else net; t0 = time.time(); g = []; ns = 0
    for n, (S, off, gt, C, g0, lw, ix) in enumerate(torch.utils.data.DataLoader(tr, a.bs, num_workers=a.workers, collate_fn=collate, pin_memory=dev == 'cuda', prefetch_factor=3), 1):
        K = a.K; p = torch.randperm(len(S))[:K]                                                # 本数をそろえる (compile の作り直しを避ける)
        if len(p) < K: p = torch.cat([p, torch.randint(0, len(S), (K - len(p),))])
        S, off, gt, g0, lw = (z[p].to(dev, non_blocking=True) for z in (S, off, gt, g0, lw))
        with torch.autocast(dev, torch.bfloat16): lx, le = f(S)
        l1, l2 = loss_fn(lx, le, off, gt, torch.isfinite(g0).float(), lw); L = l1 + .3 * l2; opt.zero_grad(set_to_none=True); L.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); g.append((l1.detach(), l2.detach())); ns += K
        if n % 200 == 0: z = torch.stack([torch.stack(q) for q in g]).mean(0).tolist(); g = []; print(f'step {n} x {z[0]:.4f} ex {z[1]:.4f} lr {sch.get_last_lr()[0]:.1e} {(time.time() - t0) / n:.3f}s/it', flush=True)
        if n % a.every == 0 or n == a.steps:
            torch.save(net.state_dict(), f'{a.out}/last.pt')
            for q, ds in vals.items(): print('VAL', n, q, show(*evaluate(net, ds, dev, workers=a.workers), ds.t), flush=True)
    print('TRACE DONE', flush=True)

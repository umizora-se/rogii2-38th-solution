"""画素から数える方式: 各画素 (縦 2 行おき x 横 1px) について、±2px / ±4px 以内を通る「注釈された線」の本数 (0,1,2,3,4 以上) を直接当てる。
クエリで 1 本ずつ探す CurveNet とは逆向き。土台 (エンコーダ、デコーダ、縦に広く見る部品) は CurveNet の重みから始めて全体を学習する。
usage: python3 src/dense.py train OUT STEPS [INIT]         b01-b11 で学習 (b12 は使わない)。OUT/ema.pt
       python3 src/dense.py feat CKPT PART CAND_DIR OUT.pkl   候補の線に沿った特徴を作る"""
import sys, os, json, time, random, pickle, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path[:0] = ['src', 'data', 'eda']
from model import CurveNet, sine_pos, FastGN
from data import WindowDataset, well_list, load_target
RAD, NC = (2.0, 4.0), 5; FLIP = int(os.environ.get('FLIP', 0))


class DenseNet(nn.Module):
    def __init__(s, ext=0):
        super().__init__(); s.net = CurveNet('tu-convnext_tiny', None, n_queries=40, stride=2, proto=1, proto_ext=ext, proto_style=int(ext > 0)); s.net.fast()       # ext: 縦に見る範囲を広げる層の数
        s.out = nn.Sequential(FastGN(8, 64), nn.GELU(), nn.Conv2d(64, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, NC * len(RAD), 1))

    def forward(s, img):
        n = s.net; x = ((img.float() / 255. - .5) / .25).to(memory_format=torch.channels_last); f = n.unet.encoder(x); d = n.unet.decoder(f); a = n.in32(f[-1]); h, w = a.shape[-2:]
        t = n.enc(a.flatten(2).transpose(1, 2) + sine_pos(h, w, a.shape[1], img.device) + n.lvl[0]); _, y = n.ehead(d, t.transpose(1, 2).reshape(len(img), -1, h, w), n.f4(f), feat=True)
        return s.out(y).unflatten(1, (len(RAD), NC))                # (B, 半径, 本数, H/2, W)


def counts(tx, W):
    """tx (g, h): 行ごとの x (無い所は NaN) -> (半径, h, W) の本数 (0..4)"""
    j, r = (~torch.isnan(tx)).nonzero(as_tuple=True); x = tx[j, r]; out = []
    for R in RAD:
        D = torch.zeros(tx.shape[1] * (W + 1), device=tx.device); a = torch.ceil(x - R).long().clamp(0, W); b = (torch.floor(x + R).long() + 1).clamp(0, W); o = torch.ones_like(x); D.index_add_(0, r * (W + 1) + a, o); D.index_add_(0, r * (W + 1) + b, -o)
        out.append(D.view(-1, W + 1).cumsum(1)[:, :W].round().long().clamp(0, NC - 1))
    return torch.stack(out)


def loss_fn(o, batch):
    tot = 0.; B = len(o); logs = {}
    for b in range(B):
        W = o.shape[-1]; h = o.shape[-2]; T = counts(batch['tx'][b, :int(batch['ng'][b]), ::2][:, :h].float(), W); z = batch['zmask'][b, ::2][:h].bool(); dark = batch['img'][b].amin(0)[::2][:h] < 170; dark = Fn.max_pool2d(dark[None, None].float(), (1, 5), 1, (0, 2))[0, 0] > 0
        for k in range(len(RAD)):
            ce = Fn.cross_entropy(o[b, k].float().flatten(1).t(), T[k].flatten(), reduction='none').view(h, W); P = z & (T[k] > 0); N = z & (T[k] == 0) & dark; E = z & (T[k] == 0) & ~dark; m = lambda M: (ce * M).sum() / M.sum().clamp(min=1)
            lp, ln, le = m(P), m(N), m(E); tot = tot + lp + ln + .3 * le
            for nm, v in (('p', lp), ('n', ln), ('e', le)): logs[f'{nm}{int(RAD[k])}'] = logs.get(f'{nm}{int(RAD[k])}', 0) + float(v.detach()) / B
    return tot / B, logs


def train(out, steps, init, ext=0, lr=5e-5, seed=5):
    os.makedirs(out, exist_ok=True); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); dev = torch.device('cuda'); torch.cuda.set_per_process_memory_fraction(.85); torch.backends.cudnn.benchmark = True
    import tifffile
    ex = set(pd.read_csv('runs/exclude_shift.csv', dtype=str).id); wl = [w for w in well_list([f'b{k:02d}' for k in range(1, 12)]) if w[0] not in ex]; I = pd.read_csv('runs/img_info.csv', dtype={'id': str}).set_index('id').photo; wl = [w for w in wl for _ in range({'PALETTE': 6, 'RGB': 1}.get(I.get(w[0], 'RGB'), 5))]
    acc = 2; ds = WindowDataset(wl, H=1600, Wc=1536, n_max=40, length=steps * acc, seed=seed, narrow=.5); it = iter(torch.utils.data.DataLoader(ds, batch_size=1, num_workers=8, pin_memory=True))
    m = DenseNet(ext).to(dev); r = m.net.load_state_dict(torch.load(init, map_location=dev, weights_only=False)['model'], strict=False); print('init', init, 'ext', ext, 'lr', lr, '足りない重み', r.missing_keys[:5], '余る重み', len(r.unexpected_keys), 'wells', len(wl), flush=True)
    used = ('unet.encoder', 'unet.decoder', 'in32', 'lvl', 'enc.', 'ehead'); new = []; old = []
    for n, p in m.net.named_parameters(): p.requires_grad_(n.startswith(used) and not n.startswith('ehead.out')); p.requires_grad and old.append(p)
    new = list(m.out.parameters()); opt = torch.optim.AdamW([{'params': old, 'lr': lr}, {'params': new, 'lr': 5e-4}], weight_decay=.05); sc = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * .5 * (1 + np.cos(np.pi * min(1, s / steps))))
    ema = {k: v.detach().clone() for k, v in m.state_dict().items()}; m.train(); m.compile(); agg = {}; t0 = time.time()
    for st in range(1, steps + 1):
        for _ in range(acc):
            b = {k: v.to(dev, non_blocking=True) if torch.is_tensor(v) else v for k, v in next(it).items()}
            with torch.autocast('cuda', dtype=torch.bfloat16): o = m(b['img'])
            l, lg = loss_fn(o, b); (l / acc).backward()
            for k, v in {**lg, 'loss': float(l.detach())}.items(): agg[k] = agg.get(k, 0) + v / acc
        torch.nn.utils.clip_grad_norm_(old + new, 1.); opt.step(); sc.step(); opt.zero_grad(set_to_none=True)
        if st % 5 == 0:
            dc = min(.999, (1 + st) / (100 + st)) ** 5
            with torch.no_grad():
                for k, v in m.state_dict().items(): ema[k].lerp_(v, 1 - dc) if v.dtype.is_floating_point else ema[k].copy_(v)
        if st % 100 == 0: print(f'step {st}', ' '.join(f'{k}={v / 100:.4f}' for k, v in agg.items()), f'{(time.time() - t0) / st:.3f}s/it', flush=True); agg = {}
        if st % 5000 == 0 or st == steps: torch.save({'model': ema, 'step': st, 'ext': ext}, f'{out}/ema.tmp'); os.replace(f'{out}/ema.tmp', f'{out}/ema.pt')
    print('done', flush=True)


@torch.no_grad()
def prob_maps(m, im, dev, tile=1536, step=1024):
    """画像 (H,W,3) -> (半径, 本数, 800, W) の確率 (float16, GPU)。2048px より広い画像は横に分ける"""
    H, W = im.shape[:2]
    def run(a):
        h, w = a.shape[:2]; x = np.full((1600, max(1536, (w + 31) // 32 * 32), 3), 255, np.uint8); x[:h, :w] = a; t = torch.from_numpy(x).permute(2, 0, 1)[None].to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16): o = m(t)
        return torch.softmax(o[0, ..., :w].float(), 1).half()
    if W <= 2048: return (run(im) + torch.flip(run(im[:, ::-1]), [-1])) / 2 if FLIP else run(im)          # FLIP: 左右反転との平均
    xs = sorted({min(a, W - tile) for a in range(0, W - tile + step, step)}); bd = [0] + [(xs[k] + tile + xs[k + 1]) // 2 for k in range(len(xs) - 1)] + [W]
    return torch.cat([run(im[:, x:x + tile])[..., bd[k] - x:bd[k + 1] - x] for k, x in enumerate(xs)], -1)


def feats(P, polys, p0):
    """P: prob_maps の出力, polys: 候補ごとの (x, 行番号), p0: 今の採点モデルの確率 -> 候補ごとの特徴"""
    n = len(polys); dev = P.device; G = torch.full((n, 800), float('nan'), device=dev)
    for k, (x, r) in enumerate(polys): G[k, torch.as_tensor(r, device=dev)] = torch.as_tensor(x, dtype=torch.float32, device=dev)
    ok = ~torch.isnan(G); X = torch.nan_to_num(G, nan=0.).round().long().clamp(0, P.shape[-1] - 1); R = torch.arange(800, device=dev)[None].expand(n, -1); Q = P[:, :, R, X].float()                 # (半径, 本数, n, 800)
    near = ((G[:, None] - G[None]).abs() <= 4) & ok[:, None] & ok[None]; pr = torch.as_tensor(p0, dtype=torch.float32, device=dev); o = torch.argsort(-pr, stable=True); rk = torch.empty(n, dtype=torch.long, device=dev); rk[o] = torch.arange(n, device=dev)
    up = (near & (rk[None, :, None] < rk[:, None, None])).sum(1); nb = (near * pr[None, :, None]).sum(1); L = ok.sum(1).clamp(min=1); mean = lambda v: ((v * ok).sum(1) / L).cpu().numpy(); ge = torch.flip(torch.cumsum(torch.flip(Q, [1]), 1), [1]); E = (Q * torch.arange(NC, device=dev)[None, :, None, None]).sum(1); D = {}
    for q, Rr in enumerate(RAD):
        a = ge[q, 1]; D[f'd{int(Rr)}_any'] = mean(a); D[f'd{int(Rr)}_n'] = mean(E[q]); D[f'd{int(Rr)}_rank'] = mean(ge[q].gather(0, (up + 1).clamp(max=NC - 1)[None])[0]); D[f'd{int(Rr)}_lo'] = mean((a < .3).float())
        s = torch.stack([(a[:, u:u + 200] * ok[:, u:u + 200]).sum(1) / ok[:, u:u + 200].sum(1).clamp(min=1) + (ok[:, u:u + 200].sum(1) < 20) * 9. for u in range(0, 800, 200)]); D[f'd{int(Rr)}_min'] = s.amin(0).clamp(max=1).cpu().numpy()
    D['d_up'] = mean(up.float()); D['d_nb'] = mean(nb); D['d_ex'] = mean(E[1] - nb); return D


def feat(ck, part, cdir, out):
    from tiffwin import TiffRows
    from bnimg import set_img_bn
    from submit_trace_paths import paths
    dev = torch.device('cuda'); torch.cuda.set_per_process_memory_fraction(float(os.environ.get('MF', .4))); z = torch.load(ck, map_location=dev, weights_only=False); m = DenseNet(z.get('ext', 0)).to(dev); m.load_state_dict(z['model']); m.eval(); set_img_bn(m, True); print(ck, z['step'], flush=True)
    d, store = pickle.load(open(f'{cdir}/{part}.pkl', 'rb')); ch = pd.read_pickle(f'{cdir}/{part}_choice.pkl')[['id', 'wi', 'k', 'p']]; pth = paths(part); ids = list(dict.fromkeys(ch.id)); n = int(os.environ.get('N', 0)); ids = ids if not n else [ids[k] for k in np.random.RandomState(0).permutation(len(ids))[:n]]; rows = []; t0 = time.time()
    g0 = dict(list(ch.groupby('id')))
    for c, i in enumerate(ids):
        rd = TiffRows(pth[i])
        for wi, e in g0[i].groupby('wi'):
            y0, pl = store[i][wi]; P = prob_maps(m, rd.read(y0, y0 + 1600), dev); Z = []
            for k in e.k: q = np.asarray(pl[k]).reshape(-1, 2); q = q[q[:, 0] >= 0]; r = (q[:, 1] - y0) // 2; s = (r >= 0) & (r < 800); Z.append((q[s, 0], r[s].astype(np.int64)))
            rows.append(pd.DataFrame({'id': i, 'wi': wi, 'k': e.k.values, **feats(P, Z, e.p.values)}))
        rd.close()
        if c % 50 == 49: print(c + 1, f'{time.time() - t0:.0f}s', flush=True)
    pd.concat(rows, ignore_index=True).to_pickle(out); print('FEAT DONE', len(ids), flush=True)


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'train': train(a[2], int(a[3]), a[4] if len(a) > 4 else 'runs/cnxt_proto_arc/last.pt', *(f(x) for f, x in zip((int, float, int), a[5:8])))
    else: feat(*a[2:6])

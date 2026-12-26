"""図面の継ぎ目 (区切り) の行を画像から見つける小さなモデル。窓 (1600 行) を濃淡 800 x 768 に縮めて入力し、2 行おき 800 点の確率を出す。教材は eda/brk_data.py。
継ぎ目では正解の線が別々の線に分かれるので、予測の線もそこで分ける (src/submit_trace.py の SPLIT)。
usage: python3 src/brk.py train OUT [--steps N]   /   python3 src/brk.py pred OUT b12|test   -> OUT/pred_<part>.pkl = {id: {y0: 確率 (800,) float16}}
       python3 src/brk.py cuts OUT b12|test <しきい値>   -> OUT/cuts_<part>_<しきい値>.pkl = {id: {y0: [(行, None)]}}"""
import os, sys, pickle, time, argparse, glob, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(ROOT, q) for q in ('src', 'data', 'eda')]
from tiffwin import TiffRows
V = int(os.environ.get('BRK_V', 1)); WD = 768 if V == 1 else 1024; K3 = np.ones((3, 3), np.uint8)   # BRK_V=2: カラー 3 色 + 細線を残した濃淡の 4 チャンネル、縦は原寸 1600 行、横 1024


def prep(im):
    if V == 2:
        if im.shape[0] < 1600: im = np.concatenate([im, np.full((1600 - im.shape[0],) + im.shape[1:], 255, np.uint8)])
        return np.ascontiguousarray(cv2.resize(np.dstack([im, cv2.erode(im.min(2), K3)]), (WD, 1600), interpolation=cv2.INTER_AREA).transpose(2, 0, 1))
    g = im.min(2)
    if g.shape[0] < 1600: g = np.concatenate([g, np.full((1600 - g.shape[0], g.shape[1]), 255, np.uint8)])
    return np.stack([cv2.resize(g, (WD, 800), interpolation=cv2.INTER_AREA), cv2.resize(cv2.erode(g, K3), (WD, 800), interpolation=cv2.INTER_AREA)])


class DS(torch.utils.data.Dataset):
    def __init__(s, parts, length, seed=0):
        s.W = []
        for q in parts: s.W += list(pickle.load(open(f'{ROOT}/runs/brk/{q}.pkl', 'rb')).values())
        s.B = [w for w in s.W if w[2]]; s.L, s.seed = length, seed
    def __len__(s): return s.L
    def __getitem__(s, n):
        rng = np.random.default_rng((s.seed, n))
        while True:
            if rng.random() < .5: ip, H, rows, z0, z1 = s.B[rng.integers(len(s.B))]; y0 = int(rows[rng.integers(len(rows))] - rng.uniform(60, 1540))
            else: ip, H, rows, z0, z1 = s.W[rng.integers(len(s.W))]; y0 = int(rng.uniform(z0 - 400, max(z0 - 399, z1 - 400)))
            try: rd = TiffRows(ip); im = rd.read(y0, y0 + 1600); rd.close(); break
            except Exception: pass
        x = prep(im); t = np.zeros(800, np.float32); j = np.arange(800) * 2 + 1
        for r in rows:
            if y0 - 20 < r < y0 + 1620: t = np.maximum(t, np.exp(-.5 * ((j - (r - y0)) / 6) ** 2))
        if rng.random() < .5: x = x[:, :, ::-1]
        if rng.random() < .3: x = x[:, ::-1]; t = t[::-1]
        if rng.random() < .3: x = (255 - (255 - x.astype(np.float32)) * rng.uniform(.6, 1.0)).astype(np.uint8)
        if V == 2 and rng.random() < .3: x = np.concatenate([x[:3][rng.permutation(3)], x[3:]])
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(t))


class Net(nn.Module):
    def __init__(s):
        super().__init__(); import segmentation_models_pytorch as smp
        s.b = smp.encoders.get_encoder('resnet18', in_channels=2 if V == 1 else 4, weights=None if a.mode == 'pred' else 'imagenet'); s.l = nn.ModuleList([nn.Conv2d(c, 96, 1) for c in (64, 128, 256)]); s.h = nn.Sequential(nn.Conv1d(288, 160, 5, 1, 2), nn.GELU(), nn.Conv1d(160, 160, 9, 1, 4), nn.GELU(), nn.Conv1d(160, 1, 1))
    def forward(s, x):
        f = s.b(x.float().div(127.5).sub(1))[2:5]; o = 0
        for l, q in zip(s.l, f): q = l(q); o = o + Fn.interpolate(torch.cat([q.mean(3), q.amax(3), q.amin(3)], 1), size=200 * V, mode='linear', align_corners=False)
        return Fn.interpolate(s.h(o), size=800, mode='linear', align_corners=False)[:, 0]


class Wins(torch.utils.data.Dataset):
    """坑井の全部の窓 (1600 行ごと)"""
    def __init__(s, part):
        if part == 'test': P = {os.path.basename(p)[:-4]: p for p in sorted(glob.glob(f'{ROOT}/data/test_images_*/*.tif'))}
        else: P = {i: v[0] for i, v in pickle.load(open(f'{ROOT}/runs/brk/{part}.pkl', 'rb')).items()}
        import tifffile
        s.it = [(i, p, y) for i, p in P.items() for y in range(0, tifffile.TiffFile(p).pages[0].shape[0], 1600)]; s.rd = (None, None)
    def __len__(s): return len(s.it)
    def __getitem__(s, n):
        i, p, y = s.it[n]
        if s.rd[0] != i: s.rd[1] and s.rd[1].close(); s.rd = (i, TiffRows(p))
        return torch.from_numpy(prep(s.rd[1].read(y, y + 1600))), n


def peaks(p, th):
    c = p >= th; e = np.flatnonzero(np.diff(np.r_[0, c.astype(np.int8), 0])); return [int(a + np.argmax(p[a:b])) for a, b in zip(e[::2], e[1::2])]


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('mode'); a.add_argument('out'); a.add_argument('part', nargs='?', default='b12'); a.add_argument('th', nargs='?', type=float, default=.5); a.add_argument('--steps', type=int, default=6000); a.add_argument('--bs', type=int, default=12); a.add_argument('--lr', type=float, default=5e-4); a.add_argument('--workers', type=int, default=6); a.add_argument('--mem', type=float, default=.18)
    a.add_argument('--parts', default='b01,b02,b03,b04,b05,b06,b07,b08,b09,b10,b11'); a.add_argument('--seed', type=int, default=0); a = a.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.mode == 'cuts':
        P = pickle.load(open(f'{a.out}/pred_{a.part}.pkl', 'rb')); C = {}
        for i, d in P.items():
            for y0, p in d.items():
                k = peaks(p.astype(np.float32), a.th)
                if k: C.setdefault(i, {})[y0] = [(float(y0 + 2 * j + 1), None) for j in k]
        pickle.dump(C, open(f'{a.out}/cuts_{a.part}_{a.th}.pkl', 'wb')); msg = f'{a.part} th {a.th}: 継ぎ目 {sum(len(v) for d in C.values() for v in d.values())} 窓 {sum(len(d) for d in C.values())} 坑井 {len(C)}/{len(P)}'
        if a.part != 'test':
            G = pickle.load(open(f'{ROOT}/runs/brk/{a.part}.pkl', 'rb')); det = [(i, r) for i, d in C.items() for v in d.values() for r, _ in v]; gt = [(i, r) for i, v in G.items() for r in v[2]]; gi = {}; di = {}
            for i, r in gt: gi.setdefault(i, []).append(r)
            for i, r in det: di.setdefault(i, []).append(r)
            ok = sum(1 for i, r in det if i in gi and min(abs(r - q) for q in gi[i]) <= 40); rec = sum(1 for i, r in gt if i in di and min(abs(r - q) for q in di[i]) <= 40); inz = sum(1 for i, r in det if G[i][3] - 20 <= r <= G[i][4] + 20)
            msg += f' | 見つけた所が正解 {ok}/{len(det)} (採点範囲の中 {inz}、その中での割合 {ok / max(1, inz):.2f})、正解のうち見つけた {rec}/{len(gt)} = {rec / max(1, len(gt)):.2f}'
        print(msg); sys.exit()
    torch.manual_seed(a.seed)
    dev = 'cuda'; torch.cuda.set_per_process_memory_fraction(a.mem); torch.backends.cudnn.benchmark = True; net = Net().to(dev).to(memory_format=torch.channels_last)
    if a.mode == 'pred':
        net.load_state_dict(torch.load(f'{a.out}/last.pt', map_location=dev)); net.eval(); ds = Wins(a.part); R = {}; BS = 16 if V == 1 else 6; t0 = time.time()
        with torch.no_grad():
            for b, (x, n) in enumerate(torch.utils.data.DataLoader(ds, BS, num_workers=a.workers)):
                with torch.autocast(dev, torch.bfloat16): p = (torch.sigmoid(net(x.to(dev).contiguous(memory_format=torch.channels_last)).float()) + torch.sigmoid(net(x.flip(3).to(dev).contiguous(memory_format=torch.channels_last)).float())) / 2
                for q, m in zip(p.cpu().numpy().astype(np.float16), n.tolist()): i, _, y = ds.it[m]; R.setdefault(i, {})[y] = q
                if b % 200 == 0: print(b * BS, len(ds), f'{time.time() - t0:.0f}s', flush=True)
        pickle.dump(R, open(f'{a.out}/pred_{a.part}.pkl', 'wb')); print('PRED DONE', a.part, len(R), flush=True); sys.exit()
    tr = DS(a.parts.split(','), a.steps * a.bs, seed=a.seed); print('坑井', len(tr.W), '継ぎ目のある坑井', len(tr.B), flush=True); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps, pct_start=.05); t0 = time.time(); g = []
    for n, (x, t) in enumerate(torch.utils.data.DataLoader(tr, a.bs, num_workers=a.workers, pin_memory=True, prefetch_factor=3), 1):
        x, t = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last), t.to(dev, non_blocking=True)
        with torch.autocast(dev, torch.bfloat16): o = net(x)
        l = (Fn.binary_cross_entropy_with_logits(o.float(), t, reduction='none') * (1 + 20 * t)).mean(); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sch.step(); g.append(l.detach())
        if n % int(os.environ.get("LOGN", 200)) == 0: print(f"mem {torch.cuda.max_memory_allocated() / 2**30:.2f}GB", end=" "); print(f'step {n} loss {torch.stack(g).mean().item():.4f} lr {sch.get_last_lr()[0]:.1e} {(time.time() - t0) / n:.3f}s/it', flush=True); g = []
        if n % 2000 == 0 or n == a.steps: torch.save(net.state_dict(), f'{a.out}/last.pt')
    print('BRK DONE', flush=True)

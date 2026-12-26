"""つなぎ直し第 2 版の「差し替え候補の区間」ごとに、画素のモデル (src/dense.py) の確率を線に沿って集めた特徴を付ける。
DataLoader の作業側 (CPU) で区間の候補・第 2 版の見込み・教材 (b12 のみ) を作り、本体 (GPU) で画素の確率を計算する。
usage: PART=b12|test SELPKL=.. MEMBERS=.. EXTRAS=.. [FLIP=1 MF=.. N=坑井数 NW=作業数] python3 src/seg_dense.py <dense の重み> <出力フォルダ>    -> <出力>/<id>.pkl (途中から再開できる)"""
import sys, os, pickle, time
CK, OD = sys.argv[1], sys.argv[2]; sys.argv = ['x', 'seg']; os.environ.setdefault('OUT', 'runs/cand2_v4'); sys.path[:0] = ['src', 'data', 'eda']
import numpy as np, pandas as pd, torch
from cand2 import M, MS, I, KIND, TiffRows, clusters_of, metric, gt_parts, load_target, well_list
from rescore import medoid
from relink2 import window, COLS
from extras import EM
from relink_data2 import steps
from scipy.spatial import cKDTree
from dense import DenseNet, prob_maps, NC
PART = os.environ.get('PART', 'b12'); CD = 'subs/cache' if PART == 'test' else f'subs/cache_{PART}'; iA, iB = COLS.index('Alen'), COLS.index('Blen')
DF = ['p2', 'p4', 'n4', 'r4', 'r2', 'off', 'lo', 'oth']; DC = [a + s for a in ('dA_', 'dB_') for s in DF] + ['dL_' + s for s in DF]


def target(R, T, cur_n):
    """区間ごとの F の変化 (relink_data2 と同じ)。対応する正解が無い線は NaN"""
    Y = {}
    for k, (F, Q, X, b) in R.items():
        y = np.full((len(F), 4), np.nan)
        if len(F) and T:
            fs = []
            for t in T: o, P = steps(X[b], t); fs.append(((o * X[b].l).sum() + (np.isfinite(cKDTree(P).query(t.data, distance_upper_bound=4.001)[0]).sum() if len(P) else 0)) / max(1., X[b].l.sum() + len(t.data)))
            g = int(np.argmax(fs)); f0 = fs[g]; y[:, 3] = f0
            if f0 >= .3:
                t = T[g]; n = X[b].l.sum() + len(t.data); ok, gk = [], []; gy = np.clip(t.data[:, 1] / 2, 0, 799.99)
                for l in X: o, P = steps(l, t); ok.append(np.r_[0, np.cumsum(o * l.l)]); gk.append(np.isfinite(cKDTree(P).query(t.data, distance_upper_bound=4.001)[0]) if len(P) else np.zeros(len(t.data), bool))
                for j, (r0, r1, a) in enumerate(Q):
                    s0, s1 = max(0, r0 - 1), min(799, r1); h = (gy >= s0) & (gy < s1); d = lambda l, v: v[s1] - v[s0]
                    pA, lA, gA = ok[b][s1] - ok[b][s0], X[b].cl[s1] - X[b].cl[s0], gk[b][h].sum(); pB, lB, gB = (ok[a][s1] - ok[a][s0], X[a].cl[s1] - X[a].cl[s0], gk[a][h].sum()) if a >= 0 else (0, 0, 0); y[j, :3] = (pB - pA + gB - gA) - f0 * (lB - lA), lA + lB, n
        Y[k] = y.astype(np.float32)
    return Y


class DS(torch.utils.data.IterableDataset):
    def __init__(s, jobs): s.j = jobs
    def __iter__(s):
        w = torch.utils.data.get_worker_info(); torch.set_num_threads(1); ms, CO = pickle.load(open(os.environ.get('RL2', 'runs/relink2/model.pkl'), 'rb')); ix = [COLS.index(c) for c in CO]
        for i, ip, tp, sel in s.j[w.id::w.num_workers] if w else s.j:
            mw = [pickle.load(open(f'{CD}/{m}/{i}.pkl', 'rb')) for m in M]; ew = [pickle.load(open(f'{CD}/{m}/{i}.pkl', 'rb')) for m in EM]; rd = TiffRows(ip); kd = KIND[I[i]]
            if tp: cur, zone = load_target(tp); zone = np.asarray(zone, float).reshape(-1, 4); GP = metric._Parts(gt_parts(cur))
            L = list(sel.items())
            for c, (wi, ks) in enumerate(L):
                ws = [m[wi] for m in mw]; y0 = ws[0][0]; cl = clusters_of([x[1] for x in ws]); meds = [(medoid(q)[0], sum(t[1] for t in q) / len(M)) for q in cl]; im = rd.read(y0, y0 + 1600); R = window(cl, len(M), im, kd, MS, meds, ks, [x[wi][1] for x in ew]); T = []
                if tp:
                    z = zone.copy(); z[:, 1] = np.maximum(z[:, 1], y0); z[:, 3] = np.minimum(z[:, 3], y0 + 1600); z = z[z[:, 3] > z[:, 1]]; T = [cKDTree(g.pts - [0, y0]) for g in (GP.window(z) if len(z) else [])]
                Y = target(R, T, 0); O = []
                for k, (F, Q, X, b) in R.items():
                    if len(F): O.append((k, F.astype(np.float32), np.array([(r0, r1, a) for r0, r1, a in Q], np.int32), np.stack([x.g for x in X]).astype(np.float32), b, np.mean([m.predict(F[:, ix], num_threads=1) for m in ms], 0).astype(np.float32), Y[k], X[b].cl[-1]))
                yield i, c == len(L) - 1, wi, torch.from_numpy(np.ascontiguousarray(im)), {k: np.asarray(meds[k][0], np.float32) for k in ks}, O
            rd.close()


def seg_feats(P, main, O):
    """P (半径, 本数, 800, W) の確率から、区間の両側 (A: 今の線, B: 差し替え先) の平均"""
    dev = P.device; ge = torch.flip(torch.cumsum(torch.flip(P.float(), [1]), 1), [1]); E = (P[1].float() * torch.arange(NC, device=dev)[:, None, None]).sum(0); mx = torch.nn.functional.max_pool2d(ge[0, 1][None, None], (1, 17), 1, (0, 8))[0, 0]; r = torch.arange(800, device=dev); ks = list(main); G = torch.from_numpy(np.stack([main[k] for k in ks])).to(dev); out = []
    for k, F, Q, X, b, u, Y, tot in O:
        X = torch.from_numpy(X).to(dev); ok = torch.isfinite(X); x = torch.nan_to_num(X).round().long().clamp(0, P.shape[-1] - 1); R = r[None].expand_as(x); oth = G[[j for j, q in enumerate(ks) if q != k]]; nb = ((X[:, None] - oth[None]).abs() <= 4).sum(1) if len(oth) else torch.zeros_like(x); up = (nb + 1).clamp(max=NC - 1)
        p2, p4 = ge[0, 1][R, x], ge[1, 1][R, x]; V = torch.stack([p2, p4, E[R, x] - nb, ge[1][up, R, x], ge[0][up, R, x], mx[R, x] - p2, (p4 < .3).float(), (nb > 0).float()], -1) * ok[..., None]; C = torch.cat([torch.zeros(len(X), 1, V.shape[-1], device=dev), V.cumsum(1)], 1); N = torch.cat([torch.zeros(len(X), 1, device=dev), ok.float().cumsum(1)], 1)
        q = torch.from_numpy(Q).long().to(dev); s0 = q[:, 0]; s1 = q[:, 1]; a = q[:, 2]; m = lambda l: (C[l, s1] - C[l, s0]) / (N[l, s1] - N[l, s0])[:, None]; A = m(torch.full_like(a, b)); B = m(a.clamp(min=0)); B[a < 0] = float('nan'); L = (C[b, 800] / N[b, 800].clamp(min=1))[None].expand_as(A); out.append(torch.cat([A, B, L], 1).cpu().numpy().astype(np.float32))
    return out


@torch.no_grad()
def main():
    dev = torch.device('cuda'); torch.cuda.set_per_process_memory_fraction(float(os.environ.get('MF', .5))); from bnimg import set_img_bn; from submit_trace_paths import paths
    z = torch.load(CK, map_location=dev, weights_only=False); m = DenseNet(z.get('ext', 0)).to(dev); m.load_state_dict(z['model']); m.eval(); set_img_bn(m, True); os.makedirs(OD, exist_ok=True)
    sel = pd.read_pickle(os.environ['SELPKL']); P = paths(PART); TP = {w[0]: w[3] for w in well_list([PART])} if PART != 'test' else {}; ids = sorted(sel.id.unique()); N = int(os.environ.get('N', 0)); ids = [ids[k] for k in np.random.RandomState(0).permutation(len(ids))[:N or None]]; g = dict(list(sel.groupby('id'))); jobs = [(i, P[i], TP.get(i), {wi: e.k.tolist() for wi, e in g[i].groupby('wi')}) for i in ids if not os.path.exists(f'{OD}/{i}.pkl')]; print('坑井', len(ids), '残り', len(jobs), CK, z['step'], flush=True); buf = {}; t0 = time.time(); n = 0
    for i, last, wi, im, mn, O in torch.utils.data.DataLoader(DS(jobs), batch_size=None, collate_fn=lambda x: x, num_workers=int(os.environ.get('NW', 9)), prefetch_factor=4):
        D = seg_feats(prob_maps(m, im.numpy(), dev), mn, O) if O else []
        for (k, F, Q, X, b, u, Y, tot), d in zip(O, D): buf.setdefault(i, []).append((wi, k, F, Q, u, Y, float(tot), d))
        if last: pickle.dump(buf.pop(i, []), open(f'{OD}/{i}.tmp', 'wb'), protocol=4); os.replace(f'{OD}/{i}.tmp', f'{OD}/{i}.pkl'); n += 1; n % 20 == 0 and print(n, f'{time.time() - t0:.0f}s', flush=True)
    print('SEG DONE', n, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__': main()

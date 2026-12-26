"""つなぎ直し第 2 版 (src/relink2.py) の教材。区間ごとに、差し替えたときの F の変化 (の近似) を付ける。usage: NW=6 RL=runs/relink2 python3 eda/relink_data2.py b01 b02 ...   (CPU のみ)"""
import sys, pickle, os, numpy as np, pandas as pd
sys.path[:0] = ['src', 'data', 'eda']
from multiprocessing import Pool
from cand2 import *
from rescore import medoid
from relink2 import window, COLS
from extras import EM
NW = int(os.environ.get('NW', 6)); OD = os.environ.get('RL', 'runs/relink2'); XT = int(os.environ.get('XT', 0))
def steps(l, T, r0=0):
    """線 l の歩ごとの、正解 T から 4px 以内の割合"""
    g = l.g; j = np.flatnonzero(l.l > 0); n = np.maximum(2, np.ceil(l.l[j])).astype(int); r = np.repeat(np.arange(len(j)), n); t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + .5) / n[r]; P = np.column_stack([g[j][r] + (g[j + 1] - g[j])[r] * t, 2 * (j[r] + t)]); ok = np.isfinite(T.query(P, distance_upper_bound=4.001)[0]); o = np.zeros(799); o[j] = np.bincount(r, ok, len(j)) / n; return o, P
def job(a):
    i, part, ip, tp = a; mw = [pickle.load(open(f'subs/cache_{part}/{m}/{i}.pkl', 'rb')) for m in M]; ew = [pickle.load(open(f'subs/cache_{part}/{m}/{i}.pkl', 'rb')) for m in EM] if XT else []; rd = TiffRows(ip); kd = KIND[I[i]]; cur, zone = load_target(tp); zone = np.asarray(zone, float).reshape(-1, 4); GP = metric._Parts(gt_parts(cur)); out = []
    from scipy.spatial import cKDTree
    for q in np.random.default_rng(int(i, 16) % 2**32 if all(c in '0123456789abcdef' for c in i) else 0).permutation(len(mw[0]))[:NW]:
        ws = [m[q] for m in mw]; y0 = ws[0][0]; z = zone.copy(); z[:, 1] = np.maximum(z[:, 1], y0); z[:, 3] = np.minimum(z[:, 3], y0 + 1600); z = z[z[:, 3] > z[:, 1]]; G = GP.window(z) if len(z) else []
        if not G: continue
        cl = clusters_of([w[1] for w in ws]); meds = [(medoid(c)[0], sum(t[1] for t in c) / len(M)) for c in cl]; need = [k for k, c in enumerate(cl) if meds[k][1] >= .3 and (len(c) >= 2 or XT)]
        if not need: continue
        R = window(cl, len(M), rd.read(y0, y0 + 1600), kd, MS, meds, need, [e[q][1] for e in ew] if XT else None); T = [cKDTree(g.pts - [0, y0]) for g in G]
        for k, (F, Q, X, b) in R.items():
            if not len(F): continue
            fs = []
            for t in T: o, P = steps(X[b], t); fs.append(((o * X[b].l).sum() + (np.isfinite(cKDTree(P).query(t.data, distance_upper_bound=4.001)[0]).sum() if len(P) else 0)) / max(1., X[b].l.sum() + len(t.data)))
            g = int(np.argmax(fs)); f0 = fs[g]
            if f0 < .3: continue
            t = T[g]; n = X[b].l.sum() + len(t.data); ok, gk = [], []; gy = np.clip((t.data[:, 1] / 2), 0, 799.99)
            for l in X: o, P = steps(l, t); ok.append(np.r_[0, np.cumsum(o * l.l)]); gk.append(np.isfinite(cKDTree(P).query(t.data, distance_upper_bound=4.001)[0]) if len(P) else np.zeros(len(t.data), bool))
            y = []
            for r0, r1, a_ in Q:
                s0, s1 = max(0, r0 - 1), min(799, r1); h = (gy >= s0) & (gy < s1); pA = ok[b][s1] - ok[b][s0]; lA = X[b].cl[s1] - X[b].cl[s0]; gA = gk[b][h].sum()
                pB, lB, gB = (ok[a_][s1] - ok[a_][s0], X[a_].cl[s1] - X[a_].cl[s0], gk[a_][h].sum()) if a_ >= 0 else (0, 0, 0)
                y.append(((pB - pA + gB - gA) - f0 * (lB - lA), lA + lB, n))
            y = np.array(y); d = pd.DataFrame(F, columns=COLS); d['y'], d['span'], d['n'], d['f0'] = y[:, 0], y[:, 1], y[:, 2], f0; d['id'] = i; d['part'] = part; d['wi'] = q; d['k'] = k; d['r0_'] = [x[0] for x in Q]; d['alt'] = [x[2] for x in Q]; out.append(d)
    rd.close(); return pd.concat(out) if out else None
if __name__ == '__main__':
    os.makedirs(OD, exist_ok=True)
    for part in sys.argv[1:]:
        wl = well_list([part]); L = int(os.environ.get('LIMIT', 0)); wl = wl[:L] if L else wl
        with Pool(int(os.environ.get('NP', 9)), maxtasksperchild=20) as p: D = pd.concat([d for d in p.imap_unordered(job, wl, chunksize=2) if d is not None], ignore_index=True)
        D.to_pickle(f'{OD}/{part}.pkl'); print(part, len(D), 'lines', len(D.drop_duplicates(['id', 'wi', 'k'])), 'good>0', round(float((D.y > 0).mean()), 3), __import__('time').strftime('%H:%M'), flush=True)

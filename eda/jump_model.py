"""飛びが本物かを判定する LightGBM を学習用の坑井 (b09-b11) で学習する。線は提出と同じ 4 メンバーの融合。CPU のみ。"""
import sys, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path[:0] = ['src', 'data', 'eda']
from multiprocessing import Pool
from data import well_list, load_target
from rescore import gt_grids, in_zone
from tiffwin import TiffRows
from ensemble import fuse
from jumps import feats, hops, COLS, KIND
M = ['cnxt_w1536_ftlong', 'cnxt_w1536_ftlong_flip', 'cnxt_w1536_ftlong_s23', 'cnxt_w1536_ftlong_s23_flip']; I = pd.read_csv('runs/img_info.csv', dtype={'id': str}).set_index('id').photo
def covered(p, J, g, K=12, R=4):
    """飛びの横線のうち、正解の線 g から 4px 以内にある割合 (採点で正しいと数えられる分)"""
    t = (np.arange(K) + .5) / K; out = np.zeros(len(J))
    for n, j in enumerate(J):
        x, y = p[j] + (p[j + 1] - p[j]) * t, 2.0 * (j + t); i = np.arange(max(0, j - R), min(799, j + R + 1)); x0, x1 = g[i], g[i + 1]; v = np.isfinite(x0) & np.isfinite(x1)
        if not v.any(): continue
        i, x0, dx = i[v], x0[v], (x1 - x0)[v]; px, py = x[:, None] - x0, y[:, None] - 2.0 * i; u = ((px * dx + py * 2) / (dx * dx + 4)).clip(0, 1); out[n] = (np.hypot(px - u * dx, py - 2 * u).min(1) <= 4).mean()
    return out


def one(w):
    i, part, ip, tp = w
    try: mw = [pickle.load(open(f'subs/cache_{part}/{m}/{i}.pkl', 'rb')) for m in M]; rd = TiffRows(ip)
    except Exception: return None
    cur, zone = load_target(tp); X, Y = [], []; rng = np.random.default_rng(0); k = KIND[I[i]]
    for q in rng.permutation(len(mw[0]))[:10 if k == 0 else 30]:
        y0 = mw[0][q][0]; G = gt_grids(cur, y0)
        if not G: continue
        dark = rd.read(y0, y0 + 1600).min(2) < 150; O = [[g for c, g in m[q][1] if c >= .5] for m in mw]
        for s, p in fuse([m[q][1] for m in mw], mode='medoid', match=.5):
            if s < .4: continue
            J, F = feats(p, s, O, dark, rd.W, k)
            if not len(J): continue
            z = in_zone(p, y0, zone); ok = z[J] & z[J + 1]; g = max(G, key=lambda g: (np.abs(g - p) <= 6).sum()); X.append(F[ok]); Y += list(covered(p, J[ok], g))
    rd.close(); return (i, np.concatenate(X) if X else np.zeros((0, len(COLS)), np.float32), np.array(Y, np.float32))
if __name__ == '__main__':
    wl = well_list([f'b{q:02d}' for q in range(1, 12)]); wl = [w for w in wl if I[w[0]] != 'RGB' or w[1] in ('b10', 'b11')]; print('wells', len(wl), flush=True)
    with Pool(8, maxtasksperchild=20) as p: R = [r for r in p.imap_unordered(one, wl, chunksize=4) if r and len(r[1])]
    X = np.concatenate([r[1] for r in R]); C = np.concatenate([r[2] for r in R]); Y = C >= .47; g = np.concatenate([[n] * len(r[1]) for n, r in enumerate(R)]); print('jumps', len(Y), 'mostly on the annotated line', round(Y.mean(), 3), flush=True); w = np.minimum(X[:, 0], 600) * np.minimum(1, 300 / np.bincount(g)[g]); P = np.zeros(len(Y)); ms = []
    for f in range(5): tr = g % 5 != f; m = lgb.LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31, min_child_samples=100, subsample=.8, subsample_freq=1, colsample_bytree=.8, verbose=-1, n_jobs=8, random_state=f).fit(X[tr], Y[tr], sample_weight=w[tr]); P[~tr] = m.predict_proba(X[~tr])[:, 1]; ms.append(m)
    from sklearn.metrics import roc_auc_score
    print('AUC (held-out wells)', round(roc_auc_score(Y, P), 4))
    for nm, q in (('RGB', 0), ('bilevel', 1), ('palette', 2)):
        z = X[:, 13] == q; L, c, pr = X[z, 0], C[z], P[z]; base = (L * (2 * c - .94)).sum()      # 残したときの損得 (線の長さ)
        print(nm, z.sum(), 'on line', round(Y[z].mean(), 3), '| net value of jumps (length per jump): keep all %.1f' % (base / z.sum()), *('cut P<%.1f %.1f' % (t, (L * (2 * c - .94))[pr >= t].sum() / z.sum()) for t in (.3, .4, .5, .6)), 'cut >.10W %.1f' % ((L * (2 * c - .94))[X[z, 1] <= .10].sum() / z.sum()), 'perfect %.1f' % (np.maximum(0, L * (2 * c - .94)).sum() / z.sum()))
    print(dict(sorted(zip(COLS, ms[0].feature_importances_), key=lambda t: -t[1]))); pickle.dump(ms, open('runs/jump_model.pkl', 'wb'))

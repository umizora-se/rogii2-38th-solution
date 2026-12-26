"""主力 (6 メンバー) の候補の線ごとに、別のモデル 12 本 (過去の学習) の支持を特徴にする。投票には混ぜない。usage: MEMBERS=<主力> OUT=runs/cand2_a6 python3 eda/extras.py b12|test   (OUT/extras_<part>.pkl)"""
import sys, pickle, os, numpy as np, pandas as pd
sys.path[:0] = ['src', 'data', 'eda']
from multiprocessing import Pool
from cand2 import *
from rescore import medoid
EX = os.environ.get('EXTRAS', 'cnxt_clean_ft,cnxt_fine_ftlong,cnxt_w1536_ft,cnxt_w1536_ft_s7,cnxt_w1536_ftlong2_pl,r34_w1536_ft').split(','); EM = [q for e in EX for q in ((e, e[:-3] + '_flip_in') if e.endswith('_in') else (e, e[:-6] + '_flip_in_pi') if e.endswith('_in_pi') else (e, e[:-9] + '_flip_in_pi_vt') if e.endswith('_in_pi_vt') else (e, e + '_flip'))]
def job(a):
    i, part, ip, tp = a; pth = lambda m: f'subs/cache_{part}/{m}/{i}.pkl' if part != 'test' else f'subs/cache/{m}/{i}.pkl'; mw = [pickle.load(open(pth(m), 'rb')) for m in M]; ew = [pickle.load(open(pth(m), 'rb')) for m in EM]; out = []
    for wi in range(len(mw[0])):
        cl = clusters_of([m[wi][1] for m in mw]); n = len(cl)
        if not n: continue
        md = [np.asarray(medoid(c)[0], float) for c in cl]; S = np.zeros((n, len(EM))); D = np.zeros((n, len(EM))); B = np.zeros((n, len(EM))); free = []
        for e, w in enumerate(ew):
            L = [(c, np.asarray(g, float)) for c, g in w[wi][1] if c >= .05]
            if not L: free.append(0); continue
            d = np.array([[gdice(g, h, 4.0, True) for _, h in L] for g in md]); s = np.array([c for c, _ in L]); r, c = linear_sum_assignment(-np.where(d >= .5, d, 0) * (.2 + s[None])); ok = d[r, c] >= .5; S[r[ok], e] = s[c[ok]]; D[r[ok], e] = d[r[ok], c[ok]]; B[:, e] = (d * s[None]).max(1); free.append(s.sum() - s[c[ok]].sum())
        for k in range(n):
            v = S[k]; r = dict(id=i, wi=wi, k=k, x_vote=v.mean(), x_min=v.min(), x_max=v.max(), x_n=(v >= .5).mean(), x_dice=D[k].mean(), x_dice_on=D[k][D[k] > 0].mean() if (D[k] > 0).any() else 0, x_best=B[k].mean(), x_bmax=B[k].max(), x_free=np.mean(free))
            for q, e in enumerate(EX): r['xv_' + e] = S[k, 2 * q:2 * q + 2].mean(); r['xd_' + e] = D[k, 2 * q:2 * q + 2].mean()
            out.append(r)
    return pd.DataFrame(out)
if __name__ == '__main__':
    for part in sys.argv[1:]:
        wl = well_list([part]) if part != 'test' else [(os.path.basename(p)[:-4], 'test', p, None) for p in sorted(__import__('glob').glob('data/test_images_*/*.tif'))]
        with Pool(int(os.environ.get('NP', 9)), maxtasksperchild=20) as p: D = pd.concat([d for d in p.imap_unordered(job, wl, chunksize=2) if len(d)], ignore_index=True)
        D.to_pickle(f'{OUT}/extras_{part}.pkl'); print(part, len(D), __import__('time').strftime('%H:%M'), flush=True)

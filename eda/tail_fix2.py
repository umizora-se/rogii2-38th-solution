"""最後の窓に画像が少ししか無い坑井 (残り T 行以下) で、最後の窓の線を、画像の下端に合わせた窓 (src/cache_tail.py) の線に置き換える。
採用するのは、前の窓で採用した線と重なりの区間で一致する線だけ (どの線を出すかは前の窓の判断を引き継ぐ)。CPU のみ。
usage: python3 eda/tail_fix2.py <lines.pkl> <part> <出力 lines.pkl> [T=200] [mode=rep|uni] [一致の割合=0.5]
  rep: 置き換える / uni: 置き換えた線 + もとの線のうち重ならないもの"""
import sys, os, pickle, numpy as np, pandas as pd
sys.path[:0] = ['src', 'data', 'eda']
from rescore import clusters_of, medoid
from ensemble import dice
src, part, dst = sys.argv[1:4]; T = int(sys.argv[4]) if len(sys.argv) > 4 else 200; mode = sys.argv[5] if len(sys.argv) > 5 else 'rep'; AG = float(sys.argv[6]) if len(sys.argv) > 6 else .5
M = os.environ.get('TAILM', 'cnxt_proto_arc_in_pi_vt,cnxt_proto_arc_flip_in_pi_vt,cnxt_w2048_ft_in_vt,cnxt_w2048_ft_flip_in_vt').split(','); CD = 'subs/cache_tail' if part == 'test' else f'subs/cache_{part}_tail'
R = pickle.load(open(src, 'rb')); J = pd.read_csv('runs/img_info.csv', dtype={'id': str}).set_index('id'); out = {}; st = dict(wells=0, prev=0, cont=0, nomatch=0, old=0, kept=0, nocache=0)
for i, w in R.items():
    H = int(J.H[i]); n = (H - 1) // 1600; rem = H - 1600 * n
    if n < 1 or rem > T: continue
    W = {wi: (y0, L, C) for wi, y0, L, C in w}
    if n - 1 not in W: continue
    if not all(os.path.exists(f'{CD}/{m}/{i}.pkl') for m in M): st['nocache'] += 1; continue
    mw = [pickle.load(open(f'{CD}/{m}/{i}.pkl', 'rb')) for m in M]; off = mw[0][0]; s = (1600 * n - off) // 2; cl = clusters_of([x[1] for x in mw]); meds = [(medoid(c)[0], sum(t[1] for t in c) / len(M)) for c in cl]
    st['wells'] += 1; _, Lp, _ = W[n - 1]; y0, L, C = W.get(n, (1600 * n, [], [])); new = []; st['old'] += len(L)
    for k, v, g, _ in Lp:
        f = np.nonzero(np.isfinite(g))[0]
        if not len(f) or f[-1] < 790: continue
        st['prev'] += 1; gp = np.asarray(g[800 - s:], np.float64); nf = np.isfinite(gp).sum(); best = None
        for kc, (gs, vc) in enumerate(meds):
            a = gs[:s]; ag = ((np.abs(a - gp) <= 3) & np.isfinite(a) & np.isfinite(gp)).sum() / max(1, nf)
            if ag >= AG and np.isfinite(gs[s:]).sum() >= 3 and (best is None or (ag, vc) > best[0]): best = ((ag, vc), kc)
        if best is None: st['nomatch'] += 1; continue
        gs, vc = meds[best[1]]; gt = np.full(800, np.nan, np.float32); gt[:800 - s] = gs[s:]; new.append((2000 + best[1], float(max(vc, .5)), gt, [])); st['cont'] += 1
    if mode == 'uni':
        for q in L:
            if all(dice(np.asarray(q[2], np.float64), np.asarray(t[2], np.float64)) < .5 for t in new): new.append(q); st['kept'] += 1
    W[n] = (y0, new, C); out[i] = [(wi, *W[wi]) for wi in sorted(W)]
if os.environ.get('FULL'): out = {**R, **out}                 # FULL=1: 変更しない坑井もそのまま書き出す (提出用)
pickle.dump(out, open(dst, 'wb'), protocol=4); print(part, 'T', T, mode, 'AG', AG, st)

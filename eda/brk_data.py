"""図面の継ぎ目 (正解の線が終わり、すぐ下から別の線として始まる行) を全学習坑井から集める。src/brk.py の教材。-> runs/brk/<part>.pkl = {id: (画像のパス, 高さの目安, [継ぎ目の行], 採点範囲の上端, 下端)}"""
import sys, pickle, numpy as np
sys.path[:0] = ['src', 'data', 'eda']
from data import load_target, well_list
for part in sys.argv[1:]:
    D = {}; n = 0
    for i, p, ip, tp in well_list([part]):
        cur, zone = load_target(tp); z = np.asarray(zone, float).reshape(-1, 4); S, E = [], []
        for k, (c0, X) in enumerate(cur):
            ok = np.flatnonzero(X >= 0)
            if len(ok) >= 2: S.append((c0 + ok[0], X[ok[0]] / 4, k)); E.append((c0 + ok[-1], X[ok[-1]] / 4, k))
        r = sorted(b + max(0, min(a - b for a, xa, j in S if j != k and -5 <= a - b <= 80 and abs(xa - xb) <= 80)) / 2 for b, xb, k in E if any(j != k and -5 <= a - b <= 80 and abs(xa - xb) <= 80 for a, xa, j in S)); c = []
        for q in r:
            if c and q - c[-1][-1] <= 12: c[-1].append(q)
            else: c.append([q])
        rows = [float(np.median(q)) for q in c]; D[i] = (ip, float(z[:, 3].max()), rows, float(z[:, 1].min()), float(z[:, 3].max())); n += len(rows)
    pickle.dump(D, open(f'runs/brk/{part}.pkl', 'wb')); print(part, len(D), '継ぎ目のある坑井', sum(1 for v in D.values() if v[2]), '継ぎ目', n, flush=True)

"""継ぎ目の検出を、予測の線の様子で絞って切れ目にする (正解は使わない。テストでも同じ)。
規則: 確率 th 以上、かつ (その行で終わる・始まる予測の線が ENDS 本以上) または (坑井の検出が K 件以下)。K=0 なら件数の条件は使わない。
使い方: python3 eda/brk_cuts2.py runs/brk_r18 PART LINES.pkl th ENDS K  →  runs/brk_r18/cuts2_<part>_<th>_<ENDS>_<K>.pkl"""
import sys, pickle, numpy as np
sys.path[:0] = ['src', 'data', 'eda']
import torch  # noqa
from brk import peaks
out, part, LP, th, ENDS, K = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
P = pickle.load(open(f'{out}/pred_{part}.pkl', 'rb')); R = pickle.load(open(LP, 'rb')); C = {}; st = dict(det=0, kept=0, by_ends=0, by_k=0)
for i, d in P.items():
    W = {y0: [np.asarray(g, np.float64) for k, v, g, _ in L] for wi, y0, L, _ in R.get(i, [])}; det = [(y0, j) for y0, p in d.items() for j in peaks(p.astype(np.float32), th)]; st['det'] += len(det)
    for y0, j in det:
        ends = 0
        for g in W.get(y0, []):
            fa, fb = np.isfinite(g[max(0, j - 10):max(0, j - 5)]).any(), np.isfinite(g[j + 5:j + 10]).any(); ends += fa != fb
        e = ENDS > 0 and ends >= ENDS; k = K > 0 and len(det) <= K
        if e or k: C.setdefault(i, {}).setdefault(y0, []).append((float(y0 + 2 * j + 1), None)); st['kept'] += 1; st['by_ends'] += e; st['by_k'] += k
name = f'{out}/cuts2_{part}_{th}_{ENDS}_{K}.pkl'; pickle.dump(C, open(name, 'wb')); print(name, st, 'wells', len(C))

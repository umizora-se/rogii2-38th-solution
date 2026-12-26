"""CSV のポリラインを、曲線ごとの「行ごとの x」(1/4px 精度, int16) に変換して坑井ごとに保存する。
usage: python3 src/prep_targets.py data  ->  data/targets/{id}.npz
保存内容: y0[k] 曲線 k の開始行, n[k] 行数, x 連結配列 (x*4, 途切れ= -1), zone (m,4)"""
import sys, os, json, numpy as np, pandas as pd
from multiprocessing import Pool
root = sys.argv[1]; out = os.path.join(root, 'targets'); os.makedirs(out, exist_ok=True)

def curve_rows(c):
    parts = [[]]
    for p in c:
        if p is None: parts.append([])
        else: parts[-1].append(p)
    parts = [np.asarray(q, float) for q in parts if len(q) >= 2]
    if not parts: return None
    ya = int(np.floor(min(q[:, 1].min() for q in parts))); yb = int(np.ceil(max(q[:, 1].max() for q in parts)))
    x = np.full(yb - ya + 1, -1, np.int16)
    for q in parts:
        # y は単調非減少。同じ y が続く水平区間は最後の点を採用
        _, ui = np.unique(q[::-1, 1], return_index=True); Q = q[::-1][ui]
        if len(Q) < 2: continue
        yy = np.arange(int(np.ceil(Q[0, 1])), int(np.floor(Q[-1, 1])) + 1)
        x[yy - ya] = np.clip(np.round(np.interp(yy, Q[:, 1], Q[:, 0]) * 4), 0, 32767).astype(np.int16)
    return ya, x

def one(b):
    n = 0
    for ch in pd.read_csv(os.path.join(root, f'train_curves_{b}.csv'), dtype={'id': str}, chunksize=20):
        for r in ch.itertuples():
            Y0, N, X = [], [], []
            for c in json.loads(r.curves):
                res = curve_rows(c)
                if res is None: continue
                Y0.append(res[0]); N.append(len(res[1])); X.append(res[1])
            np.savez_compressed(os.path.join(out, f'{r.id}.npz'), y0=np.array(Y0, np.int32), n=np.array(N, np.int32),
                                x=np.concatenate(X) if X else np.zeros(0, np.int16), zone=np.array(json.loads(r.zone), np.float32))
            n += 1
    return b, n

if __name__ == '__main__':
    with Pool(4) as p:
        for b, n in p.imap_unordered(one, sys.argv[2:] or [f'b{i:02d}' for i in range(1, 13)]): print(b, n, flush=True)

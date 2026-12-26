"""つなぎ直し第 2 版の基本モデル (runs/relink2/model.pkl) を学習する。
b06〜b11 の区間の教材 (eda/relink_data2.py が runs/relink2/bXX.pkl に保存) から、差し替えたときの F の変化を回帰する。
元の実験の eda/relink_stack.py のうち、モデルを学習して保存する部分だけを取り出したもの。CPU のみ。
usage: python3 eda/fit_relink.py [runs/relink2]"""
import sys, glob, pickle, os, numpy as np, pandas as pd, lightgbm as lgb
sys.path[:0] = ['src', 'data', 'eda']
from relink_fit import TS, KN, NJ
from relink2 import COLS, XC

if __name__ == '__main__':
    od = sys.argv[1] if len(sys.argv) > 1 else 'runs/relink2'
    nx = [c for c in COLS if c not in XC]
    tr = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(f'{od}/b??.pkl')) if 'b12' not in f], ignore_index=True); tr = tr[tr.span > 0]
    u = (tr.y / tr.span).clip(-1, 1); q = tr.drop_duplicates('id').kind.map(KN).value_counts(normalize=True)
    w = tr.span / tr.n * tr.kind.map(KN).map((TS / q).clip(upper=4))
    ms = [lgb.LGBMRegressor(n_estimators=900, learning_rate=.04, num_leaves=63, min_child_samples=200, subsample=.7, subsample_freq=1, colsample_bytree=.4,
                            reg_lambda=5, verbose=-1, n_jobs=NJ, random_state=s).fit(tr[nx], u, sample_weight=w) for s in range(2)]
    pickle.dump((ms, nx), open(os.path.join(od, 'model.pkl'), 'wb')); print('RELINK MODEL', len(tr), tr.id.nunique(), flush=True)

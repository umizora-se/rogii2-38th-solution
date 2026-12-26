"""つなぎ直しの判定モデルの学習と、b12 の区間の表での効果 (1 本あたりの F の変化、近似)。usage: python3 eda/relink_fit.py   (b01-b11 で学習、b12 で検証)"""
import sys, glob, pickle, os, numpy as np, pandas as pd, lightgbm as lgb
sys.path[:0] = ['src', 'data', 'eda']
from relink import COLS
OD = os.environ.get('RL', 'runs/relink'); NJ = int(os.environ.get('NP', 8)); I = pd.read_csv('runs/img_info.csv', dtype={'id': str}); TS = I[I.part == 'test'].photo.value_counts(normalize=True); KN = {0: 'RGB', 1: 'MINISBLACK', 2: 'PALETTE'}
def greedy(d, g, thr=0.0, null=True):
    """線ごとに重ならない区間を、見込みの大きい順に選ぶ。戻り値: 選んだ行の印"""
    use = np.zeros(len(d), bool); key = d.lk.values; r0, r1 = d.r0.values.astype(int), d.r1.values.astype(int); nu = d.null.values > 0; ix = np.flatnonzero((g > thr) & (null | ~nu)); ix = ix[np.lexsort((-g[ix], key[ix]))]; cur = -1
    for i in ix:
        if key[i] != cur: cur = key[i]; occ = np.zeros(802, bool)
        if occ[max(0, r0[i] - 1):r1[i] + 1].any(): continue
        occ[r0[i]:r1[i]] = True; use[i] = True
    return use
if __name__ == '__main__':
    tr = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(f'{OD}/b??.pkl')) if 'b12' not in f], ignore_index=True); te = pd.read_pickle(f'{OD}/b12.pkl'); te['lk'] = te.groupby(['id', 'wi', 'k'], sort=False).ngroup()
    u = (tr.y / tr.span.clip(lower=1)).clip(-1, 1); k = tr.kind.map(KN); q = tr.drop_duplicates('id').kind.map(KN).value_counts(normalize=True); w = (tr.span / tr.n) * k.map((TS / q).clip(upper=4)); ok = tr.span > 0; print('train', len(tr), 'wells', tr.id.nunique(), flush=True)
    ms = [lgb.LGBMRegressor(n_estimators=900, learning_rate=.04, num_leaves=63, min_child_samples=200, subsample=.7, subsample_freq=1, colsample_bytree=.5, reg_lambda=5, verbose=-1, n_jobs=NJ, random_state=s).fit(tr[COLS][ok], u[ok], sample_weight=w[ok]) for s in range(2)]; pickle.dump((ms, COLS), open(f'{OD}/model.pkl', 'wb')); print(dict(sorted(zip(COLS, ms[0].booster_.feature_importance('gain').round()), key=lambda t: -t[1])[:16]))
    te['g'] = np.mean([m.predict(te[COLS]) for m in ms], 0) * te.span / te.n; te['yn'] = te.y / te.n; nl = te.groupby(te.kind.map(KN)).lk.nunique(); lw = te.drop_duplicates('lk'); te.to_pickle(f'{OD}/b12_pred.pkl')
    def rep(nm, use): s = te[use].groupby('kind').yn.sum(); r = {KN[j]: 100 * s.get(j, 0) / nl[KN[j]] for j in KN}; print(f"{nm:24s} dF% testmix {sum(r[x] * TS[x] for x in r):+.3f} " + ' '.join(f'{x[:4]} {v:+.3f}' for x, v in r.items()), '| used', int(use.sum()), 'good', round(float((te.yn[use] > 0).mean()), 3), flush=True)
    for t in (0, .001, .003, .01): rep(f'model >{t}', greedy(te, te.g.values, t))
    rep('model 差し替えのみ', greedy(te, te.g.values, .001, False)); rep('票の多い側 (A/B hit)', greedy(te, np.where(te.null > 0, -1, (te.Bsupw - te.Asupw)).astype(float), .1)); rep('上限 (正解を見て選ぶ)', greedy(te, te.yn.values, 0)); rep('上限 差し替えのみ', greedy(te, te.yn.values, 0, False)); print('今の F', te.drop_duplicates('lk').groupby('kind').f0.mean().round(4).to_dict())

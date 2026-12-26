"""区間の差し替えの見込みを、画素の特徴で補正する。b12 の坑井単位 5 分割 (乱数 2 通りの平均)。
usage: python3 eda/seg_stack.py <src/seg_dense.py の出力フォルダ> <出力の接頭辞> [src/seg_tag.py の出力フォルダ]    -> <接頭辞>_gain_<名前>.pkl ({(id, wi, k): 区間ごとの見込み (F の変化)})"""
import sys, os, glob, pickle, numpy as np, pandas as pd, lightgbm as lgb
SD, PRE, TG = (sys.argv[1], sys.argv[2], (sys.argv + [''])[3]) if __name__ == "__main__" else (None, None, ''); sys.argv = ["x"]; sys.path[:0] = ["src", "data", "eda"]
from relink2 import COLS
from relink_fit import greedy, TS, KN
DF = ['p2', 'p4', 'n4', 'r4', 'r2', 'off', 'lo', 'oth']; DC = [a + s for a in ('dA_', 'dB_', 'dL_') for s in DF]; DD = ['dD_' + s for s in DF]; NJ = int(os.environ.get('NP', 10))
KW = dict(n_estimators=500, learning_rate=.03, num_leaves=31, min_child_samples=200, subsample=.7, subsample_freq=1, colsample_bytree=.5, reg_lambda=10, verbose=-1, n_jobs=NJ)
BIG = dict(num_leaves=127, n_estimators=2000, learning_rate=.02, min_child_samples=100, colsample_bytree=.3)       # 12/18: 大きいモデルの方が良い (dF +0.64 -> +0.71)
if os.environ.get('BIG'): KW = {**KW, **BIG}
TC = [a + s for a in ('tA_', 'tB_', 'tD_') for s in ('g', 'l', 'o', 'sd')] + ['t_coh']
def add_tag(d, K, td, sfx=''):
    """src/seg_tag.py の特徴を足す。線の並びが同じことを確かめる。sfx: 2 つ目の目印モデルの列名の接尾辞"""
    L = {}; D = []
    for k in K:
        if k[0] not in L: L[k[0]] = {x[:2]: x[2] for x in pickle.load(open(f'{td}/{k[0]}.pkl', 'rb'))}
        x = L[k[0]][k[1:3]]; assert len(x) == k[3], k; D.append(x)
    d[[c + sfx for c in TC]] = np.concatenate(D); return d
def load(sd):
    F, K, Q, U, Y, T, D = [], [], [], [], [], [], []
    for f in sorted(glob.glob(f'{sd}/*.pkl')):
        i = os.path.basename(f)[:-4]
        for wi, k, f_, q, u, y, tot, d in pickle.load(open(f, 'rb')): F.append(f_); K.append((i, wi, k, len(f_))); Q.append(q); U.append(u); Y.append(y); T.append(np.full(len(f_), tot, np.float32)); D.append(d)
    n = [k[3] for k in K]; d = pd.DataFrame(np.concatenate(F), columns=COLS); D = np.concatenate(D); d[DC] = D; d[DD] = np.where(np.isnan(D[:, 8:16]), 0, D[:, 8:16]) - D[:, :8]; d['u0'] = np.concatenate(U); d[['y', 'span', 'n', 'f0']] = np.concatenate(Y); d['tot'] = np.concatenate(T); d['lk'] = np.repeat(np.arange(len(K)), n); d['id'] = np.repeat([k[0] for k in K], n); d['sp'] = d.Alen + d.Blen; return d, K
if __name__ == '__main__':
    d, K = load(SD); d['kn'] = d.kind.map(KN); ok = np.isfinite(d.y.values) & (d.span.values > 0); d['t'] = (d.y / d.span.clip(lower=1)).clip(-1, 1); ids = np.array(sorted(d.id.unique())); q = d.drop_duplicates('id').kn.value_counts(normalize=True); d['w'] = ((d.span / d.n) * d.kn.map((TS / q).clip(upper=4))).fillna(0)
    print('坑井', len(ids), '線', len(K), '区間', len(d), '教材', int(ok.sum()), flush=True); BA = ['u0'] + COLS; SM = ['u0', 'null', 'ext', 'rows', 'kind', 'W', 'vote', 'sep', 'sepx', 'frac', 'Alen', 'Blen']; V = {'base': d.u0.values}
    if TG: d = add_tag(d, K, TG)          # 目印の特徴つき: 画素のみ (new) / 画素 + 目印 (tag) を同じ分割で比べる
    for nm, fc in ((('tag', BA + DC + DD + TC),) if os.environ.get('ONLY') else (('new', BA + DC + DD), ('tag', BA + DC + DD + TC))) if TG else (('ctl', BA), ('new', BA + DC + DD), ('small', SM + DC + DD)):
        p = np.zeros(len(d))
        for r in range(2):
            fo = d.id.map(dict(zip(ids, np.random.RandomState(r).permutation(len(ids)) % 5))).values
            for c in range(5): a = ok & (fo != c); b = fo == c; p[b] += lgb.LGBMRegressor(**KW, random_state=r).fit(d.loc[a, fc], d.t[a], sample_weight=d.w[a]).predict(d.loc[b, fc]) / 2
        V[nm] = p
    if not TG: V['avg'] = (V['new'] + V['base']) / 2; V['ns'] = (V['new'] + V['small']) / 2
    ban = (d.null.values > 0) | ((d.Afin - d.Bfin) * d.rows > 20).values if TG else np.zeros(len(d), bool); yn = np.nan_to_num((d.y / d.n).values); nl = d[ok].groupby('kn').lk.nunique(); s = d.groupby('lk').sp.sum(); n_ = np.maximum(1, 2 * d.tot.values); bl = []
    for nm, p in V.items():
        g = np.where(ban, -1, p * d.sp.values / n_); b = np.cumsum([0] + [k[3] for k in K]); pickle.dump({k[:3]: g[b[j]:b[j + 1]].astype(np.float32) for j, k in enumerate(K)}, open(f'{PRE}_gain_{nm}.pkl', 'wb')); cc = np.average((p[ok] - d.t[ok]) ** 2, weights=d.w[ok])
        for t in (0, .0005, .002):
            u = greedy(d, g, t) & ok; z = pd.Series(yn[u]).groupby(d.kn.values[u]).sum(); r = {x: 100 * z.get(x, 0) / nl[x] for x in TS.index}; print(f'{nm:6s} >{t:<6} 誤差 {cc:.5f} | 1 本あたり dF% testmix {sum(r[x] * TS[x] for x in r):+.3f} ' + ' '.join(f'{x[:4]} {v:+.3f}' for x, v in r.items()), '区間', int(u.sum()), f'当たり {(yn[u] > 0).mean():.3f}', flush=True)
    u = greedy(d, np.where(ok, yn, -1), 0) & ok; z = pd.Series(yn[u]).groupby(d.kn.values[u]).sum(); r = {x: 100 * z.get(x, 0) / nl[x] for x in TS.index}; print('上限', round(sum(r[x] * TS[x] for x in r), 3), r)
    if TG: DD = DD + TC
    m = lgb.LGBMRegressor(**KW, random_state=0).fit(d.loc[ok, BA + DC + DD], d.t[ok], sample_weight=d.w[ok]); print(dict(sorted(zip(BA + DC + DD, m.booster_.feature_importance('gain').round(1)), key=lambda t: -t[1])[:20]))

"""採点モデル第 2 版の本学習 (b01-b11、正解ラベル = 本物の採点) と b12 での検証。3 つのモデル: p = 当たる確率、pf = 一致度の期待値 (外れは 0)、eg = 窓の正解の本数。
窓ごとに 2Σpf/(eg+k) が最大になる本数 k を採用する。CPU のみ。usage: python3 eda/scorer2_fit.py   (環境変数 OUT, NP, PARTS)"""
import sys, pickle
import scorer2 as S
from scorer2 import *
PARTS = os.environ.get('PARTS', ','.join(f'b{k:02d}' for k in range(1, 12))).split(',')
WC = ['n', 'sum_p', 'sum_p2', 'max_p', 'sum_cls', 'n_strong', 'p3', 'kind', 'W', 'nwin', 'w_nstrong', 'pos']


def win_table(d, p='p'):
    g = d.assign(p2=d[p] ** 2, st=d.cls > .5, hi=d[p] > .3).groupby(['id', 'wi']); return pd.DataFrame(dict(n=g.size(), sum_p=g[p].sum(), sum_p2=g.p2.sum(), max_p=g[p].max(), sum_cls=g.cls.sum(), n_strong=g.st.sum(), p3=g.hi.sum(), kind=g.kind.first(), W=g.W.first(), nwin=g.nwin.first(), w_nstrong=g.w_nstrong.first(), pos=g.pos.first(), ngt=g.ngt.max() if 'ngt' in d else 0))


def es2(d, num, eg, a=0.0):
    """num: 分子に使う列、eg: 窓の正解の本数の列"""
    o = d.sort_values(['id', 'wi', num], ascending=[True, True, False]); g = o.groupby(['id', 'wi'], sort=False); k = g.cumcount() + 1; sc = 2 * g[num].cumsum() / (o[eg] + a + k); best = sc.groupby([o.id, o.wi], sort=False).transform('max'); kb = k.where(sc >= best - 1e-12).groupby([o.id, o.wi], sort=False).transform('min'); return (k <= kb).astype(float).reindex(d.index)


def load(part): return pickle.load(open(f'{OUT}/{part}.pkl', 'rb'))


if __name__ == '__main__':
    te, S.store = load('b12'); te = add_feats(te); S.sol = pd.read_csv('data/train_curves_b12.csv', dtype={'id': str}, usecols=['id', 'curves', 'zone']).set_index('id')
    tr = add_feats(pd.concat([load(k)[0] for k in PARTS], ignore_index=True)); fa = [c for c in te.columns if c not in SKIP + ['now']]; fd = tr.id.map(dict(zip(sorted(tr.id.unique()), np.random.RandomState(1).permutation(tr.id.nunique()) % 5))).values; ok = (tr.label >= 0).values; print('train', tr.id.nunique(), 'wells', ok.sum(), 'rows', flush=True)
    big = dict(n_estimators=700, num_leaves=63, min_child_samples=100, n_jobs=NJ); mp, mf, me = [], [], []; tr['p'] = 0.0; te['p'] = te['pf'] = 0.0
    for f in range(5):                                                                 # 坑井単位の 5 分割。窓の本数モデル用に、学習側にも「見ていない坑井」の予測を作る
        T = tr[ok & (fd != f)]; m = lgb.LGBMClassifier(**{**P0, **big, 'random_state': f}).fit(T[fa], T.label); tr.loc[fd == f, 'p'] = m.predict_proba(tr.loc[fd == f, fa])[:, 1]; mp.append(m); q = lgb.LGBMRegressor(**{**P0, **big, 'random_state': f}).fit(T[fa], T.f); mf.append(q); te['p'] += m.predict_proba(te[fa])[:, 1] / 5; te['pf'] += q.predict(te[fa]).clip(0, 1) / 5; print('fold', f, flush=True)
    A = win_table(tr); A = A[A.ngt > 0]; B = win_table(te); gw = A.index.get_level_values(0); B['eg'] = 0.0
    for s in range(3): m = lgb.LGBMRegressor(n_estimators=300, learning_rate=.03, num_leaves=15, min_child_samples=100, subsample=.8, subsample_freq=1, verbose=-1, n_jobs=NJ, random_state=s).fit(A[WC], A.ngt - A.sum_p); me.append(m); B['eg'] += m.predict(B[WC]) / 3
    B['eg'] = (B.eg + B.sum_p).clip(lower=.5); te['eg'] = te.set_index(['id', 'wi']).index.map(B.eg); te['sp'] = te.set_index(['id', 'wi']).index.map(B.sum_p); v = B[B.ngt > 0]; print('窓の本数の誤差: 合計のみ %.3f 本数モデル %.3f, 平均のずれ %.3f %.3f' % ((v.sum_p - v.ngt).abs().mean(), (v.eg - v.ngt).abs().mean(), (v.sum_p - v.ngt).mean(), (v.eg - v.ngt).mean()), flush=True)
    pickle.dump(dict(mp=mp, mf=mf, me=me, fa=fa), open(f'{OUT}/models_v2.pkl', 'wb'))

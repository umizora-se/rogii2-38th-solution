"""画素の特徴つきの補正モデル (確率 p の分類) を、本番と同じ選び方 2Σp/(Σp+0.5+k) で比べる。b12 の坑井単位 5 分割 (分割の乱数 3 通りの平均)。つなぎ直しの前。
usage: python3 eda/dense_stack.py <feat_b12.pkl>[,<別の feat>...] [出力の接頭辞]   -> <接頭辞>_sel_<名前>.pkl, _pred.pkl"""
import sys, os, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path[:0] = ['src', 'data', 'eda']; FP = sys.argv[1].split(','); PRE = sys.argv[2] if len(sys.argv) > 2 else FP[0][:-4]; os.environ['OUT'] = 'runs/cand2_v4'; os.environ.setdefault('NP', '10'); sys.argv = ['x', 'lib']
import scorer2 as S
from scorer2_fit import es2
from sklearn.metrics import roc_auc_score, log_loss
WI = ['id', 'wi']; lo = lambda p: np.log(p.clip(1e-4, 1 - 1e-4) / (1 - p.clip(1e-4, 1 - 1e-4))); NJ = S.NJ
KW = dict(n_estimators=250, learning_rate=.03, num_leaves=15, min_child_samples=300, subsample=.7, subsample_freq=1, colsample_bytree=.7, reg_lambda=10, verbose=-1, n_jobs=NJ)
def table(ch, fps):
    """候補の表 (choice.pkl) + 画素の特徴 -> 補正モデルの入力"""
    d = ch.reset_index(drop=True).copy(); d['lg'] = lo(d.p); g = d.groupby(WI); d['rk'] = g.p.rank(ascending=False, method='first'); d['sp'] = g.p.transform('sum'); d['nc'] = g.p.transform('size'); dc = []
    for n, f in enumerate(fps): f = pd.read_pickle(f); c = [x for x in f if x.startswith('d')]; f = f.rename(columns={x: f'{x}_{n}' for x in c}); dc += [f'{x}_{n}' for x in c]; d = d.merge(f, on=WI + ['k'], how='left')
    return d, ['lg', 'rk', 'sp', 'nc', 'vote', 'kind'], dc
def pick(d, c): d['_s'] = d.groupby(WI)[c].transform('sum'); return es2(d, c, '_s', .5)
if __name__ == '__main__':
    d, B, dc = table(pd.read_pickle('runs/cand2_v4/b12_choice.pkl'), FP); S.store = pickle.load(open('runs/cand2_v4/b12.pkl', 'rb'))[1]; S.sol = pd.read_csv('data/train_curves_b12.csv', dtype={'id': str}, usecols=['id', 'curves', 'zone']).set_index('id')
    ids = np.array(sorted(d.id.unique())); ok = (d.label >= 0).values; d['base'] = d.use.astype(float); V = {'base': ('base', .5, None)}; print('本番の式の再現: 違い', int((pick(d, 'p') != d.base).sum()), flush=True)
    for nm, fc in (('ctl', B), ('new', B + dc)):
        d[nm] = 0.
        for r in range(3):
            fold = d.id.map(dict(zip(ids, np.random.RandomState(r).permutation(len(ids)) % 5))).values
            for q in range(5): a, b = ok & (fold != q), fold == q; d.loc[b, nm] += lgb.LGBMClassifier(**KW, random_state=r).fit(d.loc[a, fc], d.label[a]).predict_proba(d.loc[b, fc])[:, 1] / 3
    d['avg'] = .5 * d.p + .5 * d.new; v = d[ok]
    for c in ('p', 'ctl', 'new', 'avg'): print(f'{c}: AUC {roc_auc_score(v.label, v[c]):.4f} logloss {log_loss(v.label, v[c].clip(1e-4, 1 - 1e-4)):.4f}', flush=True)
    for c in ('ctl', 'new', 'avg'): d[c + '_sel'] = pick(d, c); V[c] = (c + '_sel', .5, None); print(c, int(d[c + '_sel'].sum()), '違い', int((d[c + '_sel'] != d.base).sum())); d.loc[d[c + '_sel'] > .5, WI + ['k']].to_pickle(f'{PRE}_sel_{c}.pkl')
    S.evaluate(d, V, 'base').to_csv(f'{PRE}_stack_eval.csv'); d[WI + ['k', 'label', 'p', 'ctl', 'new', 'avg']].to_pickle(f'{PRE}_stack_pred.pkl')

"""採点モデル第 2 版 (正解ラベル = 本物の採点)。候補の選び方も比べる。CPU のみ。
usage: python3 eda/scorer2.py cv     (b12 の坑井単位 5 分割で、ラベルと特徴の効果を見る)
       python3 eda/scorer2.py fit    (b01-b11 で学習、b12 で検証)"""
import sys, os, json, pickle, numpy as np, pandas as pd, lightgbm as lgb
sys.path[:0] = ['src', 'data', 'eda']; from multiprocessing import Pool
from rescore_big import add_feats
from infer import pack
import metric
OUT = os.environ.get('OUT', 'runs/cand2'); NJ = int(os.environ.get('NP', 5)); SKIP = ['id', 'part', 'wi', 'y0', 'k', 'label', 'f', 'fmax', 'track', 'ngt', 'lab_old']; NEW = ['kind', 'njump', 'ncut', 'cut_len', 'jump_len', 'jump_p', 'length', 'ink', 'ink_lo', 'gagree', 'gagree_min', 'ov_best', 'ov_union', 'ov_n']
I = pd.read_csv('runs/img_info.csv', dtype={'id': str}); K = I.set_index('id').photo; TS = I[I.part == 'test'].photo.value_counts(normalize=True); PC = lambda c: metric._parse_curves(c, ValueError, 'x')
P0 = dict(n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=60, subsample=.8, subsample_freq=1, colsample_bytree=.7, verbose=-1, n_jobs=NJ)


def fit(T, fc, y, ns=3, w=None, **kw): return [lgb.LGBMClassifier(**{**P0, **kw, 'random_state': s}).fit(T[fc], T[y], sample_weight=w) for s in range(ns)]
def prob(ms, D, fc): return np.mean([m.predict_proba(D[fc])[:, 1] for m in ms], 0)


def select(d, col, t=.5, es=None):
    """採用する候補。es=None: 基準値 t 以上。es=(a, F): 窓ごとに 2ΣpF/(E[正解の本数]+k) を最大にする k 本 (E = Σp + a)"""
    if es is None: return d.index[d[col] >= t]
    out = []
    for _, w in d.groupby('wi'):
        s = w[col].sort_values(ascending=False); p = s.values; S = 2 * es[1] * np.cumsum(p) / (p.sum() + es[0] + np.arange(1, len(p) + 1)); out += list(s.index[:int(np.argmax(S)) + 1])
    return out


def score(a):
    i, sel = a; P = []
    for wi, k in sel:
        q = store[i][wi][1][k]
        if len(q): P.append([None if x < 0 else [int(x), int(y)] for x, y in q.tolist()])
    d = metric.score_well(PC(sol.curves[i]), PC(json.dumps(pack(P))), metric._parse_zone(sol.zone[i]), details=True, chunk=1600); return i, (np.nan if d is None else d[0])


def evaluate(te, V, base):
    """V: 名前 -> (列, 基準, es)。b12 の本物のスコア"""
    R = {}
    with Pool(NJ) as p:
        for nm, (col, t, es) in V.items():
            jobs = []
            for i, d in te.groupby('id'): e = d.loc[select(d, col, t, es)]; jobs.append((i, list(zip(e.wi, e.k))))
            R[nm] = pd.Series(dict(p.imap_unordered(score, jobs, chunksize=4)))
    R = pd.DataFrame(R).dropna(); k = K.reindex(R.index); w = k.map(TS / k.value_counts(normalize=True))
    for nm in V: x = R[nm] - R[base]; print(f'{nm:22s} all {R[nm].mean():.4f} testmix {(R[nm] * w).mean():.4f} diff {(x * w).mean():+.4f} se {(x * w).std() / len(x) ** .5:.4f} | ' + ' '.join(f'{q[:4]} {x[k == q].mean():+.4f}' for q in ('RGB', 'MINISBLACK', 'PALETTE')) + f' | better {(x > .001).sum()} worse {(x < -.001).sum()}', flush=True)
    return R


if __name__ == '__main__':
    te, store = pickle.load(open(f'{OUT}/b12.pkl', 'rb')); te = add_feats(te); sol = pd.read_csv('data/train_curves_b12.csv', dtype={'id': str}, usecols=['id', 'curves', 'zone']).set_index('id')
    old = pickle.load(open('runs/rescore_big4w/b12.pkl', 'rb'))[0][['id', 'wi', 'k', 'label']].rename(columns={'label': 'lab_old'}); te = te.merge(old, on=['id', 'wi', 'k'], how='left'); ms, fo = pickle.load(open('runs/rescore_big4w/models_base+track+well.pkl', 'rb')); te['p1'] = np.mean([m.predict_proba(te[fo])[:, 1] for m in ms], 0); te['now'] = .5 * te.p1 + .5 * te.cls; V = {'now': ('now', .5, None)}
    fa = [c for c in te.columns if c not in SKIP + ['p1', 'now']]
    if sys.argv[1] == 'cv':
        ids = np.array(sorted(te.id.unique())); fold = te.id.map(dict(zip(ids, np.random.RandomState(0).permutation(len(ids)) % 5)))
        for nm, fc, y in (('old lab', fo, 'lab_old'), ('new lab', fo, 'label'), ('new lab+feat', fa, 'label')):
            te[nm] = 0.0
            for f in range(5): T = te[(fold != f) & (te[y] >= 0)]; te.loc[fold == f, nm] = prob(fit(T, fc, y, 2), te[fold == f], fc)
            te[nm + ' mix'] = .5 * te[nm] + .5 * te.cls
            V.update({nm + ' .5': (nm, .5, None), nm + ' mix.5': (nm + ' mix', .5, None), nm + ' ES': (nm, 0, (.3, 1.0))})
    else:
        tr = add_feats(pd.concat([pickle.load(open(f'{OUT}/b{k:02d}.pkl', 'rb'))[0] for k in range(1, 12)], ignore_index=True)); T = tr[tr.label >= 0]; print('train rows', len(T), 'pos', round(T.label.mean(), 3), flush=True); k = T.kind.map({0: 'RGB', 1: 'MINISBLACK', 2: 'PALETTE'}); rep = k.map(TS / k.value_counts(normalize=True)).clip(upper=4)
        big = dict(n_estimators=700, num_leaves=63, min_child_samples=100)
        for nm, fc, w in (('v2 oldfeat', fo, None), ('v2', fa, None), ('v2 w', fa, rep)):
            ms = fit(T, fc, 'label', 3, w, **big); pickle.dump((ms, fc), open(f'{OUT}/models_{nm.replace(" ", "_")}.pkl', 'wb')); te[nm] = prob(ms, te, fc); te[nm + ' mix'] = .5 * te[nm] + .5 * te.cls; V.update({nm + ' .5': (nm, .5, None), nm + ' .45': (nm, .45, None), nm + ' mix.5': (nm + ' mix', .5, None), nm + ' ES.3': (nm, 0, (.3, 1.0)), nm + ' ES.6': (nm, 0, (.6, 1.0))}); print(nm, dict(sorted(zip(fc, ms[0].feature_importances_), key=lambda t: -t[1])[:14]), flush=True)
    from sklearn.metrics import roc_auc_score, log_loss
    v = te[te.label >= 0]
    for c in dict.fromkeys(x[0] for x in V.values()): print(f'{c:18s} AUC {roc_auc_score(v.label, v[c]):.4f} logloss {log_loss(v.label, v[c].clip(1e-4, 1 - 1e-4)):.4f}', flush=True)
    R = evaluate(te, V, 'now'); R.to_csv(f'{OUT}/eval_{sys.argv[1]}.csv'); te[['id', 'wi', 'k', 'label', 'f', 'kind'] + [c for c in dict.fromkeys(x[0] for x in V.values())]].to_pickle(f'{OUT}/pred_{sys.argv[1]}.pkl')

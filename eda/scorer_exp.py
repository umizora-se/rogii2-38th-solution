"""採点モデルの学習方法の比較。学習側 5,498 坑井の「見ていない坑井への予測」(5 分割) で、坑井平均のスコアの近似 S = 2ΣF/(正解の本数 + 採用本数) をテストの画像形式の割合で重み付けして比べる (b12 の 415 坑井より誤差が小さい)。CPU のみ。"""
import sys, pickle, time
import scorer2 as S
from scorer2 import *
from scorer2_fit import load, PARTS
def es_fast(wkey, num, eg):
    """wkey: 窓の番号 (0..nw-1)。窓ごとに 2Σnum/(eg+k) が最大の本数を選ぶ。戻り値: 採用するか"""
    o = np.lexsort((-num, wkey)); w = wkey[o]; v = num[o]; st = np.r_[True, w[1:] != w[:-1]]; i0 = np.flatnonzero(st); gid = np.cumsum(st) - 1; cs = np.cumsum(v); cs = cs - np.r_[0, cs][i0][gid]; k = np.arange(len(w)) - i0[gid] + 1; sc = 2 * cs / (eg[o] + k); mx = np.maximum.reduceat(sc, i0)[gid]; kb = np.minimum.reduceat(np.where(sc >= mx - 1e-12, k, 10 ** 9), i0)[gid]; out = np.zeros(len(w), bool); out[o] = k <= kb; return out
class Proxy:
    def __init__(s, d, kindw=True):
        """d: 正解ラベルのある行だけの表"""
        s.w = d.groupby(['id', 'wi'], sort=False).ngroup().values; s.nw = s.w.max() + 1; f = np.r_[True, s.w[1:] != s.w[:-1]]; s.first = np.unique(s.w, return_index=True)[1]; s.G = d.ngt.values[s.first]; s.well = pd.factorize(d.id.values[s.first])[0]; s.F = d.f.values * (d.label.values == 1); s.ids = pd.unique(d.id.values[s.first]); k = K.reindex(s.ids); s.kw = k.map(TS / k.value_counts(normalize=True)).values
    def __call__(s, num, p, a=.3, sel=None):
        eg = np.bincount(s.w, p, s.nw)[s.w] + a; m = es_fast(s.w, num, eg) if sel is None else sel; sc = 2 * np.bincount(s.w, s.F * m, s.nw) / (s.G + np.bincount(s.w, m, s.nw)); return np.bincount(s.well, sc) / np.bincount(s.well)
def show(nm, x, b, kw): d = (x - b) * kw; print(f'{nm:44s} S {np.mean(x * kw):.4f} 差 {d.mean():+.4f} se {d.std() / len(d) ** .5:.4f}  {time.strftime("%H:%M")}', flush=True)
if __name__ == '__main__':
    tr = add_feats(pd.concat([load(k)[0] for k in PARTS], ignore_index=True)); tr = tr[tr.label >= 0].sort_values(['id', 'wi', 'k']).reset_index(drop=True); fd = tr.id.map(dict(zip(sorted(tr.id.unique()), np.random.RandomState(1).permutation(tr.id.nunique()) % 5))).values; P = Proxy(tr); fa = [c for c in tr.columns if c not in SKIP]; ID = ['w_cls_mean', 'nwin', 'w_ncand', 'w_nstrong']; n = tr.id.map(tr.groupby('id').size()).values; k = tr.kind.map({0: 'RGB', 1: 'MINISBLACK', 2: 'PALETTE'}); wk = k.map(TS / K.reindex(P.ids).value_counts(normalize=True)).values
    W1 = 1 / n; W1 = W1 / W1.mean(); Wk = W1 * wk; Wk /= Wk.mean(); Wh = n ** -.5 * wk; Wh /= Wh.mean(); base = dict(n_estimators=700, num_leaves=63, min_child_samples=100, n_jobs=NJ); small = dict(n_estimators=400, num_leaves=31, min_child_samples=400, colsample_bytree=.5, reg_lambda=5.0, n_jobs=NJ)
    X = {'今の学習方法': (fa, None, base), '坑井の重みを均等に': (fa, W1, base), '+ 画像形式の割合': (fa, Wk, base), '重みは平方根 + 形式': (fa, Wh, base), '坑井固有の特徴なし': ([c for c in fa if c not in ID], None, base), '坑井固有なし + 均等 + 形式': ([c for c in fa if c not in ID], Wk, base), '小さいモデル': (fa, None, small), '小さいモデル + 均等 + 形式': (fa, Wk, small), '小さい + 平方根 + 形式 + 固有なし': ([c for c in fa if c not in ID], Wh, small)}; O = {}; b0 = None
    v = .5 * tr.cls.values; show('票 0.5 以上', P(None, v, sel=tr.cls.values >= .5), P(None, v, sel=tr.cls.values >= .5), P.kw)
    for nm, (fc, w, kw) in X.items():
        p = np.zeros(len(tr)); A = tr[fc].to_numpy(np.float32)
        for f in range(5): m = fd != f; p[~m] = lgb.LGBMClassifier(**{**P0, **kw, 'random_state': f}).fit(A[m], tr.label.values[m], sample_weight=None if w is None else w[m]).predict_proba(A[~m])[:, 1]
        O[nm] = p; x = P(p, p); b0 = x if b0 is None else b0; show(nm, x, b0, P.kw)
    mix = np.mean([O[c] for c in O], 0); show('全部の平均', P(mix, mix), b0, P.kw); pickle.dump(O, open('runs/scorer_exp.pkl', 'wb'))

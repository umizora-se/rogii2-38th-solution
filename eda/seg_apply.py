"""区間の補正モデル (eda/seg_stack.py の new) を b12 全部で作り、テストの区間の見込みを出す。usage: python3 eda/seg_apply.py <b12 の seg フォルダ> <test の seg フォルダ> <出力 gain.pkl> [乱数の数=4] [<b12 の目印>,<test の目印> (src/seg_tag.py。指定すると消す差し替えも外す)]   BIG=1 で大きいモデル"""
import sys, os, glob, pickle, shutil, tempfile; A, T, O = sys.argv[1:4]; NS = int(sys.argv[4]) if len(sys.argv) > 4 else 4; TA, TT = (sys.argv[5].split(",") + [""])[:2] if len(sys.argv) > 5 else ("", ""); sys.argv = ['x']; sys.path[:0] = ['src', 'data', 'eda']
from seg_stack import *
d, K = load(A); d = add_tag(d, K, TA) if TA else d; kn = d.kind.map(KN); ok = np.isfinite(d.y.values) & (d.span.values > 0); q = kn[~d.id.duplicated()].value_counts(normalize=True); w = ((d.span / d.n) * kn.map((TS / q).clip(upper=4))).fillna(0); y = (d.y / d.span.clip(lower=1)).clip(-1, 1); fc = ['u0'] + COLS + DC + DD + (TC if TA else []); mb = d[DC + DD + ['u0']].mean()
ms = [lgb.LGBMRegressor(**KW, random_state=s).fit(d.loc[ok, fc], y[ok], sample_weight=w[ok]) for s in range(NS)]; del d; pickle.dump((ms, fc), open(O[:-4] + '_model.pkl', 'wb')); print('学習', int(ok.sum()), flush=True)
G = {}; fs = sorted(glob.glob(f'{T}/*.pkl')); acc = []; nseg = 0
for s in range(0, len(fs), 50):
    with tempfile.TemporaryDirectory() as t:
        for f in fs[s:s + 50]: os.symlink(os.path.abspath(f), f'{t}/{os.path.basename(f)}')
        e, K = load(t); e = add_tag(e, K, TT) if TT else e
    g = np.mean([m.predict(e[fc]) for m in ms], 0) * e.sp.values / np.maximum(1, 2 * e.tot.values); g = np.where((e.null.values > 0) | ((e.Afin - e.Bfin) * e.rows > 20).values, -1, g) if TA else g; b = np.cumsum([0] + [k[3] for k in K]); G.update({k[:3]: g[b[j]:b[j + 1]].astype(np.float32) for j, k in enumerate(K)}); acc.append(e[DC + DD + ['u0']].mean()); nseg += len(e)
pickle.dump(G, open(O, 'wb')); print('テスト 坑井', len(fs), '線', len(G), '区間', nseg); print(pd.DataFrame({'b12': mb, 'test': pd.concat(acc, axis=1).mean(1)}).round(3).T.to_string())

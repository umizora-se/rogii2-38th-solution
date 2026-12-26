"""b12 全部で補正モデルを作り、テストの線を選び直す。usage: python3 eda/dense_apply.py <b12 の feat,..> <test の feat,..> <出力 sel.pkl>"""
import sys, os; F1, F2, O = sys.argv[1].split(','), sys.argv[2].split(','), sys.argv[3]; sys.argv = ['x', 'eda']
sys.path[:0] = ['src', 'data', 'eda']
from dense_stack import *
a, B, dc = table(pd.read_pickle(os.environ.get('BCH', 'runs/cand2_v4/b12_choice.pkl')), F1); t, _, _ = table(pd.read_pickle(os.environ.get('TCH', 'runs/cand2_v4/test_choice.pkl')), F2); ok = (a.label >= 0).values; t['new'] = 0.; print('特徴の抜け b12 %.5f test %.5f' % (a[dc[0]].isna().mean(), t[dc[0]].isna().mean()))
for s in range(15): t['new'] += lgb.LGBMClassifier(**KW, random_state=s).fit(a.loc[ok, B + dc], a.label[ok]).predict_proba(t[B + dc])[:, 1] / 15
t['avg'] = .5 * t.p + .5 * t.new; u = pick(t, 'avg') > .5; b = pick(t, 'p') > .5; print('テスト: 今', int(t.use.sum()), '再現の違い', int((b != t.use).sum()), '新', int(u.sum()), '変わった線', int((u != t.use).sum()), '種類別', (u != t.use).groupby(t.kind).sum().to_dict()); print('特徴の平均 b12/test', {c: (round(a[c].mean(), 3), round(t[c].mean(), 3)) for c in dc[:10]}); t.loc[u, WI + ['k']].to_pickle(O)

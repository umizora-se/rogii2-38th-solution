"""提出ファイルの作成 (採点モデル第 2 版 + 線のつなぎ直し第 2 版)。CPU のみ。
usage: MEMBERS=<主力> OUT=runs/cand2_xx EXTRAS=<別モデル、反転は自動> python3 src/submit_relink.py subs/<名前> [窓の本数への加算=0.5] [つなぎ直しの閾値=0.0005]"""
import sys, os, pickle, zipfile
sys.path[:0] = ['src', 'data', 'eda']
import numpy as np, pandas as pd
from multiprocessing import Pool
from cand2 import M, MS, I, KIND, TiffRows, clusters_of, jfeats, polyline, predict, metric
from rescore import medoid
from rescore_big import add_feats
from relink2 import window, splice, COLS
from extras import EM
from infer import pack, to_json
from thin import thin_rdp
OUT = os.environ['OUT']; name = sys.argv[1]; A = float(sys.argv[2]) if len(sys.argv) > 2 else .5; TH = float(sys.argv[3]) if len(sys.argv) > 3 else .0005; PART = os.environ.get('PART', 'test'); CD = 'subs/cache' if PART == 'test' else f'subs/cache_{PART}'
ms, CO = pickle.load(open(os.environ.get('RL2', 'runs/relink2/model.pkl'), 'rb')); IXC = [COLS.index(c) for c in CO]; iA, iB = COLS.index('Alen'), COLS.index('Blen'); SEL = {}


def final(g, vote, O, dark, W, kd, y0):
    J, F = jfeats(g, vote, O, dark, W, kd)
    if len(J): F[:, 4] *= 4 / len(M)
    return polyline(g, y0, set(J[predict(MS, F) < .4].tolist()) if len(J) else set())


def one(a):
    i, path, sel = a; mw = [pickle.load(open(f'{CD}/{m}/{i}.pkl', 'rb')) for m in M]; ew = [pickle.load(open(f'{CD}/{m}/{i}.pkl', 'rb')) for m in EM]; rd = TiffRows(path); kd = KIND[I[i]]; P = []; n = 0
    for wi, ks in sel.items():
        ws = [m[wi] for m in mw]; y0 = ws[0][0]; cl = clusters_of([w[1] for w in ws]); meds = [(medoid(c)[0], sum(t[1] for t in c) / len(M)) for c in cl]; im = rd.read(y0, y0 + 1600); dark = im.min(2) < 150; O = [[g for c, g in w[1] if c >= .5] for w in ws]; R = window(cl, len(M), im, kd, MS, meds, ks, [x[wi][1] for x in ew] if ew else None)
        for k in ks:
            g, v = meds[k]; F, Q, X, b = R.get(k, (np.zeros((0, 1)), [], [], 0))
            if len(F): gain = np.mean([m.predict(F[:, IXC], num_threads=1) for m in ms], 0) * (F[:, iA] + F[:, iB]) / max(1, 2 * X[b].cl[-1]); g, c = splice(g, Q, gain, [x.g for x in X], TH); n += c
            p = final(g, v, O, dark, rd.W, kd, y0)
            if p: P.append(p)
    rd.close(); return i, to_json(thin_rdp(pack(P), 1.0)), n


def choose(te):
    from scorer_exp import es_fast
    Z = pickle.load(open(os.environ.get('MODEL', 'runs/cand2/models_v2.pkl'), 'rb')); te = add_feats(te).sort_values(['id', 'wi', 'k']).reset_index(drop=True); p = np.mean([m.predict_proba(te[Z['fa']])[:, 1] for m in Z['mp']], 0); wk = te.groupby(['id', 'wi'], sort=False).ngroup().values; te['p'] = p; te['use'] = es_fast(wk, p, np.bincount(wk, p)[wk] + A); return te


if __name__ == '__main__':
    te = choose(pickle.load(open(f'{OUT}/{PART}.pkl', 'rb'))[0]); te.drop(columns=['part'], errors='ignore').to_pickle(f'{OUT}/{PART}_choice.pkl'); d = te[te.use]
    if PART == 'test': from predict_test import find_tif; path = find_tif; ids = pd.read_csv('data/sample_submission.csv', dtype=str).id.tolist()
    else: from data import well_list; WL = {w[0]: w[2] for w in well_list([PART])}; path = WL.get; ids = [i for i in WL if i in set(te.id)]
    print('members', len(M), 'extras', len(EM), 'candidates', len(te), 'used', len(d), '| lines per window', te.groupby('kind').apply(lambda x: x.use.sum() / len(x.groupby(['id', 'wi']))).round(2).to_dict(), flush=True)
    jobs = [(i, path(i), {wi: e.k.tolist() for wi, e in g.groupby('wi')}) for i, g in d.groupby('id')]
    with Pool(int(os.environ.get('NP', 9)), maxtasksperchild=20) as p: R = {i: (c, n) for i, c, n in p.imap_unordered(one, jobs, chunksize=2)}
    df = pd.DataFrame({'id': ids, 'curves': [R[i][0] if i in R else '[]' for i in ids]}); os.makedirs(name, exist_ok=True)
    with zipfile.ZipFile(f'{name}/submission.csv.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z: z.writestr('submission.csv', df.to_csv(index=False))
    n = [len(metric._parse_curves(c, ValueError, 'x')) for c in df.curves]; print('wrote', name, round(os.path.getsize(f'{name}/submission.csv.zip') / 1e6), 'MB', 'wells', len(df), 'empty', int((df.curves == '[]').sum()), 'curves/well', np.mean(n), 'max', max(n), '差し替えた区間', sum(v[1] for v in R.values()))
    if PART != 'test':
        sol = pd.read_csv(f'data/train_curves_{PART}.csv', dtype={'id': str}, usecols=['id', 'curves', 'zone']).set_index('id'); PC = lambda c: metric._parse_curves(c, ValueError, 'x'); s = {}
        for i, c in zip(df.id, df.curves):
            r = metric.score_well(PC(sol.curves[i]), PC(c), metric._parse_zone(sol.zone[i]), details=True, chunk=1600)
            if r is not None: s[i] = r[0]
        s = pd.Series(s); k = I.reindex(s.index); J = pd.read_csv('runs/img_info.csv', dtype={'id': str}); TS = J[J.part == 'test'].photo.value_counts(normalize=True); w = k.map(TS / k.value_counts(normalize=True)); s.to_csv(f'{name}/score.csv'); print('b12 の本物のスコア (間引き後)', len(s), 'wells all', round(s.mean(), 4), 'testmix', round((s * w).mean(), 4))

"""候補の採点モデルを全学習バッチ (b01-b11, 約 5,500 坑井) で学習し、b12 で検証する。メンバーは長い学習のモデル単体 (反転なし)。
窓をまたいで候補をつないだ「坑井全体の線」の特徴 (長さ、平均確信度など) と坑井単位の統計を加える。
usage: python3 eda/rescore_big.py feats   (特徴量を runs/rescore_big/<part>.pkl に保存)
       python3 eda/rescore_big.py fit     (学習と b12 での検証)"""
import sys, os, pickle, json, numpy as np, pandas as pd
sys.path.insert(0, 'src'); sys.path.insert(0, 'data'); sys.path.insert(0, 'eda')
from multiprocessing import Pool
from data import well_list, load_target
from rescore import feats, gt_grids, labels, clusters_of
MS = os.environ.get('MEMBERS', 'cnxt_w1536_ftlong').split(','); OUT = os.environ.get('OUT', 'runs/rescore_big'); os.makedirs(OUT, exist_ok=True)

def img_w(p):
    import tifffile
    try: return tifffile.TiffFile(p).pages[0].shape[1]
    except Exception:
        from PIL import Image; Image.MAX_IMAGE_PIXELS = None; return Image.open(p).size[0]

def one(a):
    i, part, ip, tp = a
    fs = [f'subs/cache_{part}/{m}/{i}.pkl' if part != 'test' else f'subs/cache/{m}/{i}.pkl' for m in MS]
    if not all(os.path.exists(f) for f in fs): return None
    mw = [pickle.load(open(f, 'rb')) for f in fs]; wins = mw[0]; W = float(img_w(ip))
    curves, zone = load_target(tp) if tp else (None, None); recs = []; store = []; prev = None; tid = 0
    for wi, ws in enumerate(zip(*mw)):
        y0 = ws[0][0]; cl = clusters_of([w[1] for w in ws]); rows, grids = feats(cl, len(MS), W)
        lab, fb = labels(grids, gt_grids(curves, y0), y0, zone) if tp else (np.zeros(len(grids), int), np.zeros(len(grids)))
        # 窓をまたぐ接続: 前の窓の末尾の x と、この窓の先頭の x が 6px 以内なら同じ線
        ends = []
        for k, g in enumerate(grids):
            ok = np.flatnonzero(np.isfinite(g)); head = g[ok[0]] if len(ok) and ok[0] < 40 else np.nan; tail = g[ok[-1]] if len(ok) and ok[-1] >= 760 else np.nan
            t = -1
            if prev is not None and np.isfinite(head):
                d = [abs(head - pt) if np.isfinite(pt) else 1e9 for pt, _ in prev]
                if d and min(d) <= 6: t = prev[int(np.argmin(d))][1]
            if t < 0: t = tid; tid += 1
            ends.append((tail, t)); rows[k].update(id=i, part=part, wi=wi, y0=y0, k=k, label=int(lab[k]), f=float(fb[k]), track=t, cls=float(rows[k]['vote']), nwin=len(wins))
        prev = ends; recs += rows; store.append((y0, grids))
    return i, recs, store

def build():
    for part in [f'b{k:02d}' for k in range(1, 13)]:
        if os.path.exists(f'{OUT}/{part}.pkl'): continue
        with Pool(8, maxtasksperchild=20) as p: res = [r for r in p.imap_unordered(one, well_list([part]), chunksize=4) if r]
        df = pd.DataFrame([x for _, recs, _ in res for x in recs]); pickle.dump((df, {i: s for i, _, s in res} if part == 'b12' else {}), open(f'{OUT}/{part}.pkl', 'wb'))   # 線の形は検証用の b12 だけ保存 (ディスク節約); print(part, len(res), len(df), flush=True)

def add_feats(df):
    g = df.groupby(['id', 'track']).cls
    df['tr_len'] = g.transform('size'); df['tr_mean'] = g.transform('mean'); df['tr_min'] = g.transform('min'); df['tr_max'] = g.transform('max'); df['tr_cov'] = df.tr_len / df.nwin
    w = df.groupby('id')
    df['w_ncand'] = w.cls.transform('size') / df.nwin; df['w_nstrong'] = w.cls.transform(lambda s: (s > 0.5).sum()) / df.nwin; df['w_cls_mean'] = w.cls.transform('mean')
    ww = df.groupby(['id', 'wi']).cls
    df['win_nstrong'] = ww.transform(lambda s: (s > 0.5).sum()); df['win_rel'] = df.win_nstrong - df.w_nstrong; df['pos'] = df.wi / df.nwin
    return df

def fit():
    import lightgbm as lgb
    from ensemble import to_polylines
    from infer import pack
    import metric
    tr = add_feats(pd.concat([pickle.load(open(f'{OUT}/b{k:02d}.pkl', 'rb'))[0] for k in range(1, 12)], ignore_index=True)); te, store = pickle.load(open(f'{OUT}/b12.pkl', 'rb')); te = add_feats(te)
    base = [c for c in tr.columns if c not in ('id', 'part', 'wi', 'y0', 'k', 'label', 'f', 'track', 'nwin', 'pos') and not c.startswith(('tr_', 'w_', 'win_'))]
    sets = {'base': base, 'base+track+well': base + ['tr_len', 'tr_mean', 'tr_min', 'tr_max', 'tr_cov', 'w_ncand', 'w_nstrong', 'w_cls_mean', 'win_nstrong', 'win_rel', 'nwin', 'pos']}
    T = tr[tr.label >= 0]; print('train rows', len(T), 'pos', round(T.label.mean(), 3), flush=True)
    val = set(pd.read_csv('runs/r34_v2_s1_full/val_pred.csv', dtype=str, usecols=['id']).id)
    sol = pd.read_csv('data/train_curves_b12.csv', dtype={'id': str}, usecols=['id', 'curves', 'zone']).set_index('id'); PC = lambda c: metric._parse_curves(c, ValueError, 'x')
    def run(col, t):
        sc = {}
        for i, d in te.groupby('id'):
            s = {(r.wi, r.k): getattr(r, col) for r in d.itertuples()}; P = []
            for wi, (y0, grids) in enumerate(store[i]): P += to_polylines([(s[(wi, k)], g) for k, g in enumerate(grids)], y0, t)
            r = metric.score_well(PC(sol.curves[i]), PC(json.dumps(pack(P))), metric._parse_zone(sol.zone[i]), details=True, chunk=1600)
            if r is not None: sc[i] = r[0]
        s = pd.Series(sc); return round(s[~s.index.isin(val)].mean(), 4), round(s[s.index.isin(val)].mean(), 4)
    for t in (0.4, 0.5, 0.6): print("cls t", t, '(other315, val100)', run('cls', t), flush=True)
    for name, fc in sets.items():
        ps = []; ms = []
        for seed in range(3):
            m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1); m.fit(T[fc], T.label); ms.append(m); ps.append(m.predict_proba(te[fc])[:, 1])
        te['p'] = np.mean(ps, 0); pickle.dump((m, fc), open(f'{OUT}/model_{name}.pkl', 'wb')); pickle.dump((ms, fc), open(f'{OUT}/models_{name}.pkl', 'wb'))
        imp = pd.Series(m.feature_importances_, fc).sort_values(ascending=False); print(name, 'top', list(imp.index[:8]), flush=True)
        for t in (0.35, 0.45, 0.55): print(name, 'model t', t, run('p', t), flush=True)

def predict(out, mix, t):
    import glob, zipfile
    from ensemble import to_polylines
    from infer import pack, to_json
    from thin import thin_rdp
    ids = pd.read_csv('data/sample_submission.csv', dtype=str).id.tolist(); paths = {os.path.basename(p)[:-4]: p for p in glob.glob('data/test_images_*/*.tif')}
    f = f'{OUT}/test.pkl'
    if not os.path.exists(f):
        with Pool(8, maxtasksperchild=20) as p: res = [r for r in p.imap_unordered(one, [(i, 'test', paths[i], None) for i in ids], chunksize=4) if r]
        pickle.dump((pd.DataFrame([x for _, recs, _ in res for x in recs]), {i: s for i, _, s in res}), open(f, 'wb'))
    te, store = pickle.load(open(f, 'rb')); te = add_feats(te); ms, fc = pickle.load(open(f'{OUT}/models_base+track+well.pkl', 'rb'))
    te['s'] = mix * np.mean([m.predict_proba(te[fc])[:, 1] for m in ms], 0) + (1 - mix) * te.cls; G = {i: d for i, d in te.groupby('id')}; rows = []
    for i in ids:
        P = []
        if i in G:
            s = dict(zip(zip(G[i].wi, G[i].k), G[i].s))
            for wi, (y0, grids) in enumerate(store[i]): P += to_polylines([(s[(wi, k)], g) for k, g in enumerate(grids)], y0, t)
        rows.append(to_json(thin_rdp(pack(P), 1.0)))
    os.makedirs(out, exist_ok=True); zp = os.path.join(out, 'submission.csv.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z: z.writestr('submission.csv', pd.DataFrame({'id': ids, 'curves': rows}).to_csv(index=False))
    n = [len(json.loads(r)) for r in rows]; print(f'wrote {zp} ({os.path.getsize(zp) / 1e6:.0f} MB) wells={len(ids)} empty={sum(c == 0 for c in n)} curves/well mean={np.mean(n):.1f} max={max(n)}', flush=True)

if __name__ == '__main__':
    if sys.argv[1] == 'feats': build()
    elif sys.argv[1] == 'fit': fit()
    else: predict(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))

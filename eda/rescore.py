"""候補の採点モデル（表形式）。融合した候補ごとに特徴量を作り、「正解の曲線と F>=0.5 で合うか」を LightGBM で当てて、
融合の票の代わりに足切りに使う。b12 の検証 100 坑井以外で学習し、検証 100 坑井で本来の指標を測る。
usage: python3 eda/rescore.py [--members a b ...]   (候補は subs/cache_b12/<member>/<id>.pkl)"""
import sys, os, pickle, argparse, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, 'src'); sys.path.insert(0, 'data')
from scipy.optimize import linear_sum_assignment
from ensemble import dice, to_polylines
from infer import pack
from data import well_list, load_target
from evaluate import score

G = 800


def clusters_of(cands_per_model, match=0.5):
    """ensemble.fuse と同じ対応付け。戻り値: クラスタのリスト（各要素は (m, cls, grid) のリスト）。"""
    cl = []
    for m, cands in enumerate(cands_per_model):
        if not cands: continue
        if cl:
            reps = [np.nanmean(np.stack([g for _, _, g in c]), 0) if len(c) > 1 else c[0][2] for c in cl]
            D = np.array([[dice(rep, g) for _, g in cands] for rep in reps])
            ri, ci = linear_sum_assignment(-D); used = set()
            for i, j in zip(ri, ci):
                if D[i, j] >= match: cl[i].append((m, cands[j][0], cands[j][1])); used.add(j)
            for j, (c, g) in enumerate(cands):
                if j not in used: cl.append([(m, c, g)])
        else:
            cl = [[(m, c, g)] for c, g in cands]
    return cl


def medoid(c):
    if len(c) >= 3:
        ag = [sum(dice(a[2], b[2]) for b in c if b is not a) for a in c]
        return c[int(np.argmax(ag))][2], float(np.max(ag)) / (len(c) - 1)
    b = max(c, key=lambda t: t[1])
    return b[2], (dice(c[0][2], c[1][2]) if len(c) == 2 else 0.0)


def feats(cl, M, W):
    """窓内の全クラスタ -> (特徴量の行列, 採用する形のリスト)"""
    grids, rows = [], []
    for c in cl:
        g, agree = medoid(c); cls = np.array([t[1] for t in c]); ok = np.isfinite(g)
        xs = g[ok]; dx = np.abs(np.diff(xs)) if len(xs) > 1 else np.zeros(1)
        rr = np.flatnonzero(ok)
        rows.append(dict(vote=cls.sum() / M, n_mem=len(c) / M, cls_max=cls.max(), cls_min=cls.min() if len(c) == M else 0.0, cls_mean=cls.mean(), cls_std=cls.std(),
                         agree=agree, n_rows=ok.sum() / G, r0=rr[0] / G if len(rr) else 0, r1=rr[-1] / G if len(rr) else 0,
                         x_mean=np.mean(xs) / W if len(xs) else 0, x_std=np.std(xs) if len(xs) else 0, x_rng=(xs.max() - xs.min()) if len(xs) else 0,
                         dx_mean=dx.mean(), dx_p95=np.percentile(dx, 95), jump=float((dx > 30).mean()), W=W))
        grids.append(g)
    n = len(grids)
    if n:
        X = np.stack(grids); votes = np.array([r['vote'] for r in rows])
        for i in range(n):
            d = np.abs(X - X[i][None]); d[i] = np.nan
            both = np.isfinite(d)
            near = [(np.nanmean(d[j] <= 8) if both[j].sum() > 20 else 0.0) for j in range(n)]          # 他の候補と 8px 以内で重なる行の割合
            md = [np.nanmedian(d[j]) if both[j].sum() > 20 else 9999.0 for j in range(n)]
            strong = votes > 0.3; strong[i] = False
            rows[i].update(n_cand=n, n_strong=int((votes > 0.3).sum()), rank=int((votes > votes[i]).sum()), near_max=max(near) if n > 1 else 0.0,
                           near_strong=max([near[j] for j in range(n) if strong[j]], default=0.0), dist_min=min(md) if n > 1 else 9999.0,
                           dist_strong=min([md[j] for j in range(n) if strong[j]], default=9999.0),
                           vote_rel=votes[i] / max(1e-6, votes.max()), vote_top=float(votes.max()), vote_sum=float(votes.sum()))
    return rows, grids


def gt_grids(curves, y0):
    out = []
    for cy0, X in curves:
        a, b = max(cy0, y0), min(cy0 + len(X), y0 + 1600)
        if b - a < 20: continue
        t = np.full(1600, np.nan); xs = X[a - cy0:b - cy0].astype(np.float64); t[a - y0:b - y0] = np.where(xs >= 0, xs / 4.0, np.nan)
        out.append(t[::2])
    return out


def in_zone(g, y0, zone):
    ys = y0 + 2 * np.arange(G); m = np.zeros(G, bool)
    for z in zone: m |= (g >= z[0]) & (g <= z[2]) & (ys >= z[1]) & (ys <= z[3])
    return m & np.isfinite(g)


def labels(grids, gts, y0, zone, tol=4.0):
    """各候補に、正解との近似 F（区間内のみ）を付け、1 対 1 の対応で F>=0.5 を正例にする。区間内に 20 行未満の候補は -1（対象外）。"""
    n = len(grids); lab = np.zeros(n, int); fbest = np.zeros(n)
    zin = [in_zone(g, y0, zone) for g in grids]
    gin = [in_zone(t, y0, zone) for t in gts]
    F = np.zeros((n, len(gts)))
    for i, g in enumerate(grids):
        for j, t in enumerate(gts):
            hit = np.abs(g - t) <= tol
            p = (hit & zin[i]).sum() / max(1, zin[i].sum()); r = (hit & gin[j]).sum() / max(1, gin[j].sum())
            F[i, j] = 2 * p * r / (p + r) if p + r > 0 else 0
    if n and len(gts):
        ri, ci = linear_sum_assignment(-F)
        for i, j in zip(ri, ci):
            fbest[i] = F[i, j]
            if F[i, j] >= 0.5: lab[i] = 1
    for i in range(n):
        if zin[i].sum() < 20: lab[i] = -1
    return lab, fbest


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--members', nargs='+', default=['r34_w1536_ft', 'cnxt_w1536_ft', 'cnxt_w1536_ft_s7', 'r34_w1536_ft_flip', 'cnxt_w1536_ft_flip', 'cnxt_w1536_ft_s7_flip'])
    a.add_argument('--cache', default='subs/cache_b12'); a.add_argument('--out', default='runs/rescore')
    a.add_argument('--features-only', action='store_true')
    args = a.parse_args(); os.makedirs(args.out, exist_ok=True); M = len(args.members)
    import tifffile
    wl = {w[0]: w for w in well_list(['b12'])}
    ids = [i for i in wl if all(os.path.exists(os.path.join(args.cache, m, f'{i}.pkl')) for m in args.members)]
    val = set(pd.read_csv('runs/cnxt_w1536_ftlong/val_pred.csv', dtype=str, usecols=['id']).id)
    print('wells', len(ids), 'val', len([i for i in ids if i in val]), flush=True)
    recs, store = [], {}
    for i in ids:
        curves, zone = load_target(wl[i][3])
        try: W = tifffile.TiffFile(wl[i][2]).pages[0].shape[1]
        except Exception:
            from PIL import Image; Image.MAX_IMAGE_PIXELS = None; W = Image.open(wl[i][2]).size[0]
        wins = [pickle.load(open(os.path.join(args.cache, m, f'{i}.pkl'), 'rb')) for m in args.members]
        store[i] = []
        for ws in zip(*wins):
            y0 = ws[0][0]; cl = clusters_of([w[1] for w in ws])
            rows, grids = feats(cl, M, W)
            lab, fb = labels(grids, gt_grids(curves, y0), y0, zone)
            for k, r in enumerate(rows): r.update(id=i, y0=y0, k=k, label=int(lab[k]), f=float(fb[k]))
            recs += rows; store[i].append((y0, grids))
    df = pd.DataFrame(recs); df.to_pickle(os.path.join(args.out, 'feats.pkl')); pickle.dump(store, open(os.path.join(args.out, 'grids.pkl'), 'wb'))
    if args.features_only: return
    fc = [c for c in df.columns if c not in ('id', 'y0', 'k', 'label', 'f')]
    tr = df[(~df.id.isin(val)) & (df.label >= 0)]; te = df[df.id.isin(val)].copy()
    print('train rows', len(tr), 'pos rate', round(tr.label.mean(), 3), 'val rows', len(te), 'features', len(fc), flush=True)
    models = []
    for seed in range(5):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1)
        m.fit(tr[fc], tr.label); models.append(m)
    te['p'] = np.mean([m.predict_proba(te[fc])[:, 1] for m in models], 0)
    pickle.dump((models, fc), open(os.path.join(args.out, 'model.pkl'), 'wb'))
    imp = pd.Series(np.mean([m.feature_importances_ for m in models], 0), fc).sort_values(ascending=False)
    print('importance:', dict(imp.head(12).round(0)), flush=True)
    from sklearn.metrics import roc_auc_score
    tv = te[te.label >= 0]
    print('val AUC  vote', round(roc_auc_score(tv.label, tv.vote), 4), ' model', round(roc_auc_score(tv.label, tv.p), 4), flush=True)
    sol = pd.read_csv('data/train_curves_b12.csv', dtype={'id': str}, usecols=['id', 'curves', 'zone'])
    vids = [i for i in ids if i in val]; sol = sol[sol.id.isin(vids)].reset_index(drop=True); sol['Usage'] = 'Public'

    def run(col, t):
        P = {}
        for i, d in te.groupby('id'):
            sc = {(r.y0, r.k): getattr(r, col) for r in d.itertuples()}
            pieces = []
            for y0, grids in store[i]:
                pieces += to_polylines([(sc[(y0, k)], g) for k, g in enumerate(grids)], y0, t)
            P[i] = pack(pieces)
        for i in vids: P.setdefault(i, [])
        s, _ = score(sol, P, details=True); return {k: round(float(v), 4) for k, v in s.items()}

    for t in (0.4, 0.45, 0.5, 0.55): print('vote  t', t, run('vote', t), flush=True)
    for t in (0.3, 0.4, 0.5, 0.6, 0.7): print('model t', t, run('p', t), flush=True)


if __name__ == '__main__':
    main()

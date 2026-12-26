"""採点モデル第 2 版の材料。候補の線ごとに、提出と同じ形 (偽の飛びを切った折れ線) を作り、正解ラベルを本物の採点 (metric の F と 1 対 1 の対応) で付ける。
第 1 版 (eda/rescore.py) は行ごとの横のずれでラベルを付けていたため、急な線の正しい候補を誤りと教えていた。特徴に、線の下のインクの割合、飛びの切断量、線までの距離での重なりを加える。CPU のみ。
usage: python3 eda/cand2.py b12 test b01 ...   (runs/cand2/<part>.pkl に保存。b12 と test は折れ線も保存)"""
import sys, os, pickle, json, numpy as np, pandas as pd
sys.path[:0] = ['src', 'data', 'eda']; os.environ.setdefault('OMP_NUM_THREADS', '1')
from multiprocessing import Pool
from scipy.optimize import linear_sum_assignment
from data import well_list, load_target
from rescore import feats as base_feats, clusters_of
from fuse_geom import near, wlen, gdice
from tiffwin import TiffRows
from jumps import feats as jfeats, polyline, predict, KIND
import metric
M = os.environ.get('MEMBERS', 'cnxt_w1536_ftlong,cnxt_w1536_ftlong_flip,cnxt_w1536_ftlong_s23,cnxt_w1536_ftlong_s23_flip').split(','); OUT = os.environ.get('OUT', 'runs/cand2'); MS = pickle.load(open('runs/jump_model.pkl', 'rb')); I = pd.read_csv('runs/img_info.csv', dtype={'id': str}).set_index('id').photo


def parts_of(poly):
    """None で区切った折れ線 -> 断片の配列のリスト"""
    out, r = [], []
    for q in poly + [None]:
        if q is None:
            if len(r) >= 2: out.append(np.array(r, float))
            r = []
        else: r.append(q)
    return out


def gt_parts(curves):
    out = []
    for y0, X in curves:
        ok = X >= 0; e = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))); A = [np.column_stack([X[a:b] / 4.0, np.arange(y0 + a, y0 + b)]).astype(float) for a, b in zip(e[::2], e[1::2]) if b - a >= 2]
        if A: out.append(A)
    return out


IMG = int(os.environ.get('IMGFEAT', 0))      # 1: 線に沿った画像の特徴 (色、太さ、破線、罫線との重なり) も作る


def img_feats(im, g, colink):
    ok = np.flatnonzero(np.isfinite(g)); h, W = im.shape[:2]; y = np.minimum(2 * ok, h - 1); x = np.round(g[ok]).astype(int); o = np.arange(-8, 9); X = np.clip(x[:, None] + o, 0, W - 1); S = im[y[:, None], X].astype(np.int16); v = S.min(2); c = v[:, 6:11].argmin(1) + 6; n = np.arange(len(ok)); ink = v[n, c] < 170; C = S[n, c]; D = v < 170
    th = np.zeros(len(ok)); a = c.copy(); b = c.copy(); la = np.ones(len(ok), bool); lb = la.copy()
    for _ in range(8): la &= (a > 0) & D[n, np.maximum(a - 1, 0)]; a = np.where(la, a - 1, a); lb &= (b < 16) & D[n, np.minimum(b + 1, 16)]; b = np.where(lb, b + 1, b)
    th = (b - a + 1)[ink]; m = np.median(C[ink], 0) if ink.sum() > 10 else np.array([255, 255, 255.]); run = np.diff(np.flatnonzero(np.diff(np.r_[2, ink.astype(int), 2]))); gl = colink[np.clip(x[:, None] + np.arange(-1, 2), 0, W - 1)].max(1)
    return dict(cR=m[0], cG=m[1], cB=m[2], csat=m.max() - m.min(), cdev=np.abs(C[ink] - m).mean() if ink.any() else 99, cfrac=(np.abs(C - m).max(1) < 40).mean(), thick=np.median(th) if len(th) else 0, thick90=np.percentile(th, 90) if len(th) else 0, ntrans=len(run) / max(1, len(ok)), ink170=ink.mean(), bg=np.median(v[:, [0, 16]]), xoff=np.abs(c - 8)[ink].mean() if ink.any() else 9, grid=gl.mean(), grid_hi=(gl > .8).mean(), white=(v.min(1) > 200).mean())


def one(a):
    i, part, ip, tp = a; fs = [f'subs/cache_{part}/{m}/{i}.pkl' if part != 'test' else f'subs/cache/{m}/{i}.pkl' for m in M]
    if not all(os.path.exists(f) for f in fs): return None
    mw = [pickle.load(open(f, 'rb')) for f in fs]; rd = TiffRows(ip); W = rd.W; kd = KIND[I[i]]; recs, store = [], []; prev = None; tid = 0
    if tp: cur, zone = load_target(tp); zone = np.asarray(zone, float).reshape(-1, 4); GP = metric._Parts(gt_parts(cur))
    for wi, ws in enumerate(zip(*mw)):
        y0 = ws[0][0]; cl = clusters_of([w[1] for w in ws])
        if not cl: store.append((y0, [])); prev = []; continue
        rows, grids = base_feats(cl, len(M), W); im = rd.read(y0, y0 + 1600); dark = im.min(2) < 150; colink = (im.min(2) < 170).mean(0); O = [[g for c, g in w[1] if c >= .5] for w in ws]; n = len(grids); polys = []; L = [wlen(g) for g in grids]; ends = []; dk = np.pad(dark, ((0, 0), (3, 3))); H = dk.shape[0]
        for k, g in enumerate(grids):
            J, F = jfeats(g, rows[k]['vote'], O, dark, W, kd); F[:, 4] *= 4 / len(M); pr = predict(MS, F); bad = pr < .4; polys.append(polyline(g, y0, set(J[bad].tolist())) or []); sz = F[:, 0] if len(J) else np.zeros(1); tot = max(1.0, np.nansum(np.hypot(np.diff(g), 2)))
            ok = np.flatnonzero(np.isfinite(g)); xx = np.clip(np.round(g[ok]).astype(int), 0, W - 1); yy = np.minimum(2 * ok, H - 1); ink = np.stack([dk[yy, xx + 3 + s] for s in (-2, -1, 0, 1, 2)]).any(0) if len(ok) else np.zeros(1)
            head = g[ok[0]] if len(ok) and ok[0] < 40 else np.nan; tail = g[ok[-1]] if len(ok) and ok[-1] >= 760 else np.nan; t = -1
            if prev and np.isfinite(head):
                d = [abs(head - pt) if np.isfinite(pt) else 1e9 for pt, _ in prev]
                if min(d) <= 6: t = prev[int(np.argmin(d))][1]
            if t < 0: t = tid; tid += 1
            ends.append((tail, t)); ga = [gdice(g, m[2], 4.0, True) for m in cl[k] if m[2] is not g]
            rows[k].update(id=i, part=part, wi=wi, y0=y0, k=k, track=t, cls=float(rows[k]['vote']), nwin=len(mw[0]), kind=kd, njump=len(J), ncut=int(bad.sum()), cut_len=float(sz[bad].sum() / tot) if len(J) else 0.0, jump_len=float(sz.sum() / tot) if len(J) else 0.0, jump_p=float(np.average(pr, weights=sz)) if len(J) else 1.0, length=tot, ink=float(ink.mean()), ink_lo=float(np.convolve(ink, np.ones(50) / 50, 'valid').min()) if len(ink) >= 50 else float(ink.mean()), gagree=float(np.mean(ga)) if ga else 0.0, gagree_min=float(np.min(ga)) if ga else 0.0)
        v = np.array([r['vote'] for r in rows])
        for k, g in enumerate(grids):                                 # より強い候補と、線までの距離 4px 以内で重なる長さの割合
            cov = np.zeros(800, bool); best = 0.0; nb = 0
            for q in np.flatnonzero((v > v[k]) | ((v == v[k]) & (np.arange(n) < k))):
                if v[q] < .2: continue
                d = np.abs(grids[q] - g); d = d[np.isfinite(d)]
                if len(d) < 5 or np.percentile(d, 10) > 40: continue
                h = near(g, grids[q], 4.0); s = (h * L[k]).sum() / max(1e-6, L[k].sum()); best = max(best, s); nb += s > .3; cov |= h
            rows[k].update(ov_best=best, ov_union=float((cov * L[k]).sum() / max(1e-6, L[k].sum())), ov_n=nb, label=-1, f=0.0, fmax=0.0)
        if tp:
            z = zone.copy(); z[:, 1] = np.maximum(z[:, 1], y0); z[:, 3] = np.minimum(z[:, 3], y0 + 1600); z = z[z[:, 3] > z[:, 1]]; G = GP.window(z) if len(z) else []
            if G:
                P = {}
                for k, pl in enumerate(polys):
                    A = parts_of(pl)
                    c = metric._prepare_sampled([metric._Sampled(*metric._sample_curve(A))], z) if A else None
                    if c is not None: P[k] = c
                if P:
                    ks = list(P); F = np.array([[metric._pair_f(P[k], g) for g in G] for k in ks]); w = np.where(F >= .5, v[ks][:, None] + .01 + .1 * F, 0); r, c = linear_sum_assignment(-w)    # 票の多い候補を優先した 1 対 1 の対応
                    for q, k in enumerate(ks): rows[k]['label'] = 0; rows[k]['fmax'] = float(F[q].max())
                    for q, e in zip(r, c):
                        if F[q, e] >= .5: rows[ks[q]].update(label=1, f=float(F[q, e]))
                for r in rows: r['ngt'] = len(G)
        if IMG:
            for r, g in zip(rows, grids): r.update(img_feats(im, g, colink))
            Cc = np.array([[r['cR'], r['cG'], r['cB']] for r in rows]); dist = np.abs(Cc[:, None] - Cc[None]).max(2); np.fill_diagonal(dist, 999); st = v >= .3
            for k, r in enumerate(rows): q = (dist[k] < 40) & st; r.update(n_same=int(q.sum()), v_same=float(v[q].max()) if q.any() else 0.0)
        prev = ends; recs += rows; store.append((y0, [np.array([(-1, -1) if q is None else q for q in pl], np.int32).reshape(-1, 2) for pl in polys] if part in ('b12', 'test') else []))
    rd.close(); D = pd.DataFrame(recs); D[D.select_dtypes('float64').columns] = D.select_dtypes('float64').astype(np.float32); return i, D, store if part in ('b12', 'test') else None


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); NP = int(os.environ.get('NP', 9))
    for part in sys.argv[1:]:
        wl = well_list([part]) if part != 'test' else [(os.path.basename(p)[:-4], 'test', p, None) for p in sorted(__import__('glob').glob('data/test_images_*/*.tif'))]; lim = int(os.environ.get('LIMIT', 0)); wl = wl[:lim] if lim else wl
        with Pool(NP, maxtasksperchild=10) as p: R = [r for r in p.imap_unordered(one, wl, chunksize=2) if r]
        df = pd.concat([r[1] for r in R if len(r[1])], ignore_index=True); f = f'{OUT}/{part}.pkl'; pickle.dump((df, {r[0]: r[2] for r in R if r[2] is not None}), open(f + '.tmp', 'wb')); os.replace(f + '.tmp', f); print(part, len(R), len(df), 'label', df.label.value_counts().to_dict(), __import__('time').strftime('%H:%M'), flush=True)

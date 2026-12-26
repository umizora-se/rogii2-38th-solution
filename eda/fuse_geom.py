"""融合で線どうしを対応付けるときの距離を、行ごとの横のずれではなく、採点と同じ「線までの近さ」に替える。線のつなぎ方 (大きな飛びで切る) も比べる。
すべて本物の採点 (metric.score_well) で、b12 全坑井、提出済みの 4 メンバー、票のみ。CPU のみ。"""
import sys, os, json, pickle, numpy as np, pandas as pd
sys.path[:0] = ['src', 'data', 'eda']
from multiprocessing import Pool
from scipy.optimize import linear_sum_assignment
import ensemble, metric
from ensemble import to_polylines
from infer import pack
MEM = os.environ.get('MEMBERS', 'cnxt_w1536_ftlong,cnxt_w1536_ftlong_flip,cnxt_w1536_ftlong_s23,cnxt_w1536_ftlong_s23_flip').split(','); PC = lambda c: metric._parse_curves(c, ValueError, 'x')


_R = 3; _I = np.arange(800)[:, None]; _J = _I + np.arange(-_R, _R)[None]; _OK = (_J >= 0) & (_J < 799); _JC = _J.clip(0, 798); _PY = (_I - _JC) * 2.0


def near(a, b, tol):
    """a の各点が、折れ線 b から tol px 以内か (前後 3 本ずつの線分までの距離)。a, b: 2 行おき 800 点の x。"""
    x0 = b[_JC]; dx = b[_JC + 1] - x0; px = a[:, None] - x0
    with np.errstate(invalid='ignore'):
        t = np.clip((px * dx + _PY * 2.0) / (dx * dx + 4.0), 0, 1); return (((px - t * dx) ** 2 + (_PY - t * 2.0) ** 2 <= tol * tol) & _OK).any(1)


def wlen(a):
    """各点が受け持つ線の長さ (採点は長さ 1px ごと)"""
    d = np.hypot(np.diff(a), 2.0); d = np.where(np.isfinite(d), d, 0); w = np.zeros(len(a)); w[:-1] += d / 2; w[1:] += d / 2; return np.where(np.isfinite(a), np.minimum(w, 200) + 1e-3, 0)


def gdice(a, b, tol=3.0, length=False):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64); m = np.abs(a - b); m = m[np.isfinite(m)]
    if len(m) < 10 or np.percentile(m, 25) > 60: return 0.0                             # 明らかに離れた線は計算しない
    na, nb = near(a, b, tol), near(b, a, tol); wa, wb = (wlen(a), wlen(b)) if length else (np.isfinite(a) * 1.0, np.isfinite(b) * 1.0)
    return (na * wa).sum() / max(1e-9, wa.sum()) * .5 + (nb * wb).sum() / max(1e-9, wb.sum()) * .5


def cut(P, T):
    """隣の点と T px より大きく飛ぶ所で線を切る (採点で、ありもしない横線が長さとして数えられるのを防ぐ)"""
    out = []
    for c in P:
        q = []
        for p in c:
            if p is not None and q and q[-1] is not None and abs(p[0] - q[-1][0]) > T: q.append(None)
            q.append(p)
        out.append(q)
    return out


D0 = ensemble.dice; V = {'now': (D0, .5, None), 'geo': (gdice, .5, None), 'geo m.65': (gdice, .65, None), 'now cut80': (D0, .5, 80), 'now cut200': (D0, .5, 200)}


def one(i):
    mw = [pickle.load(open(f'subs/cache_b12/{m}/{i}.pkl', 'rb')) for m in MEM]; gt = PC(sol.curves[i]); z = metric._parse_zone(sol.zone[i]); r = {'id': i}; memo = {}
    for nm, (dc, mt, T) in V.items():
        key = (id(dc), mt)
        if key not in memo:
            ensemble.dice = dc; P = []
            for ws in zip(*mw): P += to_polylines(ensemble.fuse([w[1] for w in ws], mode='medoid', match=mt), ws[0][0], 0.5)
            memo[key] = P
        P = memo[key]; P = cut(P, T) if T else P; d = metric.score_well(gt, PC(json.dumps(pack(P))), z, details=True, chunk=1600)
        if d is None: return None
        r[nm] = d[0]; r[nm + '|p'], r[nm + '|m'], r[nm + '|s'] = d[1], d[2], d[3]
    return r


if __name__ == '__main__':
    sol = pd.read_csv('data/train_curves_b12.csv', dtype={'id': str}, usecols=['id', 'curves', 'zone']).set_index('id')
    ids = sorted(f[:-4] for f in os.listdir(f'subs/cache_b12/{MEM[0]}')); I = pd.read_csv('runs/img_info.csv', dtype={'id': str}); K = I.set_index('id').photo; t = I[I.part == 'test'].photo.value_counts(normalize=True); val = set(pd.read_csv('runs/r34_v2_s1_full/val_pred.csv', dtype=str, usecols=['id']).id)
    with Pool(8, maxtasksperchild=10) as p: R = pd.DataFrame([x for x in p.imap_unordered(one, ids, chunksize=2) if x]).set_index('id')
    R.to_csv('runs/fuse_geom.csv'); k = K.reindex(R.index); w = k.map(t / k.value_counts(normalize=True)); o = ~R.index.isin(val)
    for nm in V:
        x = R[nm] - R.now; print(f'{nm:11s} other315 {R[nm][o].mean():.4f} all {R[nm].mean():.4f} testmix {(R[nm] * w).mean():.4f} diff {(x * w).mean():+.4f} se {(x * w).std() / len(x) ** .5:.4f} | ' + ' '.join(f'{q[:4]} {x[k == q].mean():+.4f}' for q in ('RGB', 'MINISBLACK', 'PALETTE')) + f' | pairs {R[nm + "|p"].mean():.3f} missed {R[nm + "|m"].mean():.3f} extra {R[nm + "|s"].mean():.3f}')
    for q in ('RGB', 'MINISBLACK', 'PALETTE'): e = R[k == q]; print(q, 'score %.3f' % e.now.mean(), 'mean F of matched lines (approx) %.3f' % ((e.now * (e['now|p'] + .5 * e['now|m'] + .5 * e['now|s']) / e['now|p'].clip(lower=.1)).clip(upper=1).mean()), 'missed share %.3f' % (e['now|m'].sum() / (e['now|p'] + e['now|m']).sum()))

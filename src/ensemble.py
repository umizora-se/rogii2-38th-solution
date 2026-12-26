"""曲線単位のアンサンブル。複数モデル（または左右反転 TTA）の窓ごとの曲線候補を、x の一致度で対応付けて投票する。
各候補は (cls, grid) で、grid は窓内 2 行間隔 800 点の x（無い行は nan）。"""
import numpy as np
from scipy.optimize import linear_sum_assignment

W = 1600
G = W // 2


def window_candidates(r, t_ex=0.5, min_rows=40, xkey='x'):
    s = r.get('stride', 2) * r['scale']; out = []
    for k in range(len(r['cls'])):
        if r['cls'][k] < 0.05: continue
        rows = np.flatnonzero(r['ex'][k] > t_ex)
        if len(rows) * s < min_rows: continue
        g = np.full(G, np.nan); idx = ((rows * s) // 2).clip(0, G - 1); g[idx] = r[xkey][k, rows]
        out.append((float(r['cls'][k]), g))
    return out


def dice(a, b, tol=3.0):
    both = np.isfinite(a) & np.isfinite(b)
    ag = ((np.abs(a - b) <= tol) & both).sum()
    return 2 * ag / max(1, np.isfinite(a).sum() + np.isfinite(b).sum())


def fuse(cands_per_model, weights=None, match=0.3, mode='select'):
    """cands_per_model: モデルごとの候補リスト。戻り値: [(score, x_grid)]。score = 重み付き cls の合計 / 重みの合計（不在のモデルは 0 票）。"""
    M = len(cands_per_model)
    w = np.ones(M) / M if weights is None else np.asarray(weights, float) / np.sum(weights)
    clusters = []                                   # 各要素: list of (m, cls, grid)
    for m, cands in enumerate(cands_per_model):
        if not cands: continue
        if clusters:
            reps = [np.nanmean(np.stack([g for _, _, g in c]), 0) if len(c) > 1 else c[0][2] for c in clusters]
            D = np.array([[dice(rep, g) for _, g in cands] for rep in reps])
            ri, ci = linear_sum_assignment(-D)
            used = set()
            for i, j in zip(ri, ci):
                if D[i, j] >= match:
                    clusters[i].append((m, cands[j][0], cands[j][1])); used.add(j)
            for j, (c, g) in enumerate(cands):
                if j not in used: clusters.append([(m, c, g)])
        else:
            clusters = [[(m, c, g)] for c, g in cands]
    out = []
    for cl in clusters:
        score = sum(w[m] * c for m, c, _ in cl)
        if mode == 'medoid' and len(cl) >= 3:       # 3 つ以上なら、他のメンバーと最も一致するメンバーの形を採用
            agree = [sum(dice(a[2], b[2]) for b in cl if b is not a) for a in cl]
            best = cl[int(np.argmax(agree))]
            out.append((score, best[2])); continue
        if mode in ('select', 'medoid'):                        # 形は最も確信度の高いメンバーのものを採用（平均すると隣の曲線との中間になる）
            best = max(cl, key=lambda t: w[t[0]] * t[1])
            out.append((score, best[2])); continue
        X = np.stack([g for _, _, g in cl]); cw = np.array([w[m] * c for m, c, _ in cl])[:, None]
        present = np.isfinite(X)
        num = np.where(present, X * cw, 0).sum(0); den = np.where(present, cw, 0).sum(0)
        x = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
        # 行の存在は、メンバーの重み付き多数決
        x[den < 0.5 * cw.sum()] = np.nan
        out.append((score, x))
    return out


def to_polylines(fused, y0, t, min_pts=20, gap=8):
    res = []
    for score, x in fused:
        if score < t: continue
        rows = np.flatnonzero(np.isfinite(x))
        if len(rows) < min_pts: continue
        cur, prev = [], None
        for j in rows:
            y = int(y0 + 2 * j)
            if prev is not None and y - prev > gap: cur.append(None)
            cur.append([int(round(x[j])), y]); prev = y
        res.append(cur)
    return res

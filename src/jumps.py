"""予測の線が横に大きく飛ぶ所が本物 (急な線・折り返し) か偽物 (一瞬の誤り・乗り移り) かを判定し、偽物の所で線を切る。
採点は線の長さ 1px ごとなので、偽の飛びは長い横線として丸ごと減点される。"""
import numpy as np
MINJ = 30.0
COLS = ['size', 'size_w', 'ink', 'ink3', 'agree', 'ret_next', 'ret_prev', 'act_med', 'act95', 'njump', 'before', 'after', 'W', 'kind', 'vote', 'edge']
KIND = {'RGB': 0, 'MINISBLACK': 1, 'MINISWHITE': 1, 'PALETTE': 2}


def find(p): return np.flatnonzero(np.nan_to_num(np.abs(np.diff(p))) > MINJ)


def hops(g, j, a, b, tol=8.0, r=2):
    s = g[max(0, j - r):j + r + 2]; s = s[np.isfinite(s)]
    return len(s) > 0 and np.abs(s - a).min() <= tol and np.abs(s - b).min() <= tol


def feats(p, vote, others, dark, W, kind):
    """p: 2 行おき 800 点の x。others: メンバーごとの線のリスト。dark: (1600,W) 線の画素か。戻り値: (飛びの位置, 特徴の表)"""
    J = find(p); d = np.abs(np.diff(p)); f = d[np.isfinite(d)]; med, q95 = (np.median(f), np.percentile(f, 95)) if len(f) else (0, 0); rows = []
    for j in J:
        a, b = p[j], p[j + 1]; lo, hi = max(0, int(min(a, b))), min(dark.shape[1], int(max(a, b)) + 1); s = dark[2 * j:2 * j + 3, lo:hi]; s3 = dark[max(0, 2 * j - 4):2 * j + 7, lo:hi]
        nx, pv = p[j + 2:j + 6], p[max(0, j - 4):j]; nx, pv = nx[np.isfinite(nx)], pv[np.isfinite(pv)]; o = J[J != j]
        rows.append((abs(b - a), abs(b - a) / W, s.max(0).mean() if s.size else 0, s3.max(0).mean() if s3.size else 0, sum(any(hops(g, j, a, b) for g in L) for L in others), np.abs(nx - a).min() / abs(b - a) if len(nx) else 9, np.abs(pv - b).min() / abs(b - a) if len(pv) else 9, med, q95, len(J), (j - o[o < j].max()) if (o < j).any() else 800, (o[o > j].min() - j) if (o > j).any() else 800, W, kind, vote, min(j, 799 - j)))
    return J, np.array(rows, np.float32).reshape(-1, len(COLS))


def cut_line(p, J, fake):
    """偽の飛び J[fake] の所で線を分けた、複数の線 (同じ曲線の断片) を返す"""
    out, s = [], 0
    for j in J[fake]: q = np.full_like(p, np.nan); q[s:j + 1] = p[s:j + 1]; out.append(q); s = j + 1
    q = np.full_like(p, np.nan); q[s:] = p[s:]; out.append(q); return out


def polyline(p, y0, fake, min_pts=20, gap=8):
    """ensemble.to_polylines と同じ形式の折れ線。fake (飛びの位置の集合) の所にも切れ目 (None) を入れる"""
    rows = np.flatnonzero(np.isfinite(p))
    if len(rows) < min_pts: return None
    cur, prev = [], None
    for j in rows:
        if prev is not None and (2 * (j - prev) > gap or (prev in fake and j == prev + 1)): cur.append(None)
        cur.append([int(round(p[j])), int(y0 + 2 * j)]); prev = j
    return cur


def predict(ms, F): return np.mean([m.predict_proba(F, num_threads=1)[:, 1] for m in ms], 0) if len(F) else np.zeros(0)

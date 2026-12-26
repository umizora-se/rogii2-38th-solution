"""線のつなぎ直し。融合で選んだ線 (medoid) と、同じ線を追った他メンバーの線が食い違う区間ごとに、「他メンバー側に替える / 消す」と F がどれだけ上がるかを LightGBM で当て、上がる見込みの区間だけ差し替える。
区間の正誤は、支持するメンバー数、別の強い線との重なり (乗り移り)、インク、色、つながりの滑らかさで見分ける。"""
import sys, os, pickle, numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), 'data', 'eda']
from fuse_geom import near
from jumps import feats as jfeats, predict

S1 = ['len', 'fin', 'sup', 'supw', 'hit', 'anym', 'ovs', 'ovv', 'ink', 'dxm', 'dxx', 'd2', 'jin', 'jout', 'cdist', 'cbad', 'colr', 'lone']
COLS = [a + s for a in ('A', 'B') for s in S1] + ['D_' + s for s in ('len', 'sup', 'supw', 'ovs', 'ovv', 'ink', 'd2', 'cdist', 'anym')] + ['null', 'rows', 'r0', 'r1', 'top', 'bot', 'sep', 'sepx', 'vote', 'n_mem', 'kind', 'W', 'nref', 'refsat', 'agree_all', 'baseok', 'ncl', 'frac']


class Line:
    """1 本の線の、区間の特徴を速く引くための累積和。歩 j は行 j -> j+1"""
    def __init__(s, g, cut):
        s.g = g; d = np.abs(np.diff(g)); s.fin = np.isfinite(d); l = np.where(s.fin, np.hypot(np.nan_to_num(d), 2), 0); l[list(cut)] = 0; s.l = np.where(l > 400, 0, l); s.d = np.nan_to_num(d) * (s.l > 0); s.cl = np.r_[0, np.cumsum(s.l)]; s.C = {}; dd = np.full(800, 0.0); v = np.abs(g[2:] - 2 * g[1:-1] + g[:-2]); dd[1:-1] = np.nan_to_num(np.minimum(v, 40)); s.add('d2', dd, False)
    def add(s, k, row, w=True): st = (row[:-1] + row[1:]) / 2; s.C[k] = np.r_[0, np.cumsum(st * (s.l if w else 1))]
    def m(s, k, a, b, w=True): n = (s.cl[b] - s.cl[a]) if w else b - a; return (s.C[k][b] - s.C[k][a]) / n if n > 0 else 0.0


def colors(im, g):
    ok = np.isfinite(g); x = np.where(ok, np.round(np.nan_to_num(g)), 0).astype(int); W = im.shape[1]; h = im.shape[0]; y = np.minimum(2 * np.arange(800), h - 1); X = np.clip(x[:, None] + np.arange(-2, 3), 0, W - 1); S = im[y[:, None], X].astype(np.int16); c = S.min(2).argmin(1); C = S[np.arange(800), c]; ink = ok & (C.min(1) < 180); return C, ink


def segs(a, b, pa, pb):
    """食い違う行の区間 [r0, r1)。pa: a の行が b に近い、pb: 逆"""
    fa, fb = np.isfinite(a), np.isfinite(b); bad = (fa & ~pa) | (fb & ~pb); e = np.flatnonzero(np.diff(np.r_[0, bad.astype(np.int8), 0])); s, t = e[::2], e[1::2]; out = []
    for x, y in zip(s, t):
        if out and x - out[-1][1] <= 3: out[-1][1] = y
        else: out.append([x, y])
    return [(x, y) for x, y in out if y - x >= 3]


def window(cl, M, im, kind, jm, meds, need):
    """cl: 窓内のクラスタ。meds: [(medoid の線, 票)]。need: つなぎ直すクラスタの番号。戻り値: {k: (特徴の表, [(r0, r1, 差し替える線)], Line のリスト)}"""
    W = im.shape[1]; dark = im.min(2) < 150; O = [[] for _ in range(M)]; out = {}
    for c in cl:
        for m, s, g in c:
            if s >= .5: O[m].append(g)
    for k in need:
        c = cl[k]; base, vote = meds[k]; L = [np.asarray(t[2], np.float64) for t in c]; w = np.array([t[1] for t in c], float); n = len(c); b = int(np.argmax([t[2] is base for t in c])); X = []; q = []
        oth = [(np.asarray(g, np.float64), v) for j, (g, v) in enumerate(meds) if j != k and v >= .2]
        for a, g in enumerate(L):
            J, F = jfeats(g, vote, O, dark, W, kind)
            if len(J): F[:, 4] *= 4 / M
            X.append(Line(g, J[predict(jm, F) < .4].tolist() if len(J) else []))
        N = np.ones((n, n, 800), bool)
        for a in range(n):
            for e in range(n):
                if a != e: N[a, e] = near(L[a], L[e], 3.0)
        cs = [colors(im, g) for g in L]; sup = N.sum(1) / M; agree = (N[b].mean(0) >= .99) & np.isfinite(L[b]); ref = cs[b][0][agree & cs[b][1]]; nref = len(ref); rc = np.median(ref, 0) if nref >= 20 else np.zeros(3); sat = rc.max() - rc.min()
        for a, (l, g) in enumerate(zip(X, L)):
            f = np.isfinite(g); l.add('sup', sup[a]); l.add('supw', (N[a] * w[:, None]).sum(0) / M); ov = np.zeros(800); ow = np.zeros(800)
            for o, v in oth:
                d = np.abs(o - g); d = d[np.isfinite(d)]
                if len(d) < 3 or d.min() > 40: continue
                h = near(g, o, 4.0); ow = np.maximum(ow, h * v); ov = np.maximum(ov, h & (v >= .5))
            l.add('ovs', ov * 1.0); l.add('ovv', ow); C, ink = cs[a]; l.add('ink', ink * 1.0); dc = np.abs(C - rc).max(1) if nref >= 20 else np.zeros(800); l.add('cdist', np.where(ink, np.minimum(dc, 150), 0)); l.add('cbad', (ink & (dc > 50)) * 1.0); l.add('colr', ink * (C.max(1) - C.min(1)) * 1.0); l.add('lone', (sup[a] * M <= 1.01) * 1.0)
        def side(l, a, r0, r1):
            s0, s1 = max(0, r0 - 1), min(799, r1); L_ = l.cl[s1] - l.cl[s0]; d = l.d[s0:s1]
            if L_ <= 0: return [0.0] * len(S1)
            h = N[a, :, r0:r1].mean(1); g = l.g; ji = abs(g[r0] - g[r0 - 1]) if r0 > 0 else 0; jo = abs(g[r1] - g[r1 - 1]) if r1 < 800 else 0
            return [L_, l.fin[s0:s1].mean(), l.m('sup', s0, s1), l.m('supw', s0, s1), (h >= .8).sum() / M, (w * (h >= .8)).sum() / M, l.m('ovs', s0, s1), l.m('ovv', s0, s1), l.m('ink', s0, s1), d.mean(), d.max(), l.m('d2', s0, s1, False), np.nan_to_num(ji, nan=-1), np.nan_to_num(jo, nan=-1), l.m('cdist', s0, s1), l.m('cbad', s0, s1), l.m('colr', s0, s1), l.m('lone', s0, s1)]
        R, Q = [], []; tot = max(1., X[b].cl[-1]); ag = agree.mean(); seen = {}
        def add(a, r0, r1):
            A = side(X[b], b, r0, r1); B = side(X[a], a, r0, r1) if a >= 0 else [0.0] * len(S1); ix = [S1.index(s) for s in ('len', 'sup', 'supw', 'ovs', 'ovv', 'ink', 'd2', 'cdist', 'anym')]; dx = np.abs(L[b][r0:r1] - L[a][r0:r1]) if a >= 0 else np.zeros(1); dx = dx[np.isfinite(dx)]
            R.append(A + B + [B[i] - A[i] for i in ix] + [a < 0, r1 - r0, r0, r1, r0 == 0, r1 >= 799, dx.mean() if len(dx) else -1, dx.max() if len(dx) else -1, vote, n / M, kind, W, nref, sat, ag, np.isfinite(L[b]).mean(), len(cl), A[0] / tot]); Q.append((r0, r1, a))
        for a in range(n):
            if a == b: continue
            for r0, r1 in segs(L[b], L[a], N[b, a], N[a, b]):
                add(a, r0, r1)
                if not any(abs(r0 - u) <= 4 and abs(r1 - v) <= 4 for u, v in seen): seen[(r0, r1)] = 1; np.isfinite(L[b][r0:r1]).any() and add(-1, r0, r1)
        out[k] = (np.array(R, np.float32).reshape(-1, len(COLS)), Q, X, b)
    return out


def splice(base, Q, gain, L, thr=0.0):
    """見込みの大きい区間から順に、重ならないように差し替える"""
    g = np.array(base, np.float64); used = np.zeros(800, bool); n = 0
    for i in np.argsort(-gain):
        if gain[i] <= thr: break
        r0, r1, a = Q[i]
        if used[max(0, r0 - 1):r1 + 1].any(): continue
        g[r0:r1] = L[a][r0:r1] if a >= 0 else np.nan; used[r0:r1] = True; n += 1
    return g, n

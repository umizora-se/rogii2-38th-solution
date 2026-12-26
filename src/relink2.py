"""線のつなぎ直し 第 2 版。第 1 版 (relink.py) に、線ごとの基準 (全員が一致する部分の粗さ・色・インク・x の範囲) からのずれ、別モデル (投票に混ぜない) の支持と差し替え先を加える。"""
import sys, os, numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), 'data', 'eda']
from fuse_geom import near, gdice
from jumps import feats as jfeats, predict
from relink import Line, colors, segs, splice
S1 = ['len', 'fin', 'sup', 'supw', 'fam', 'hit', 'anym', 'ovs', 'ovv', 'ovn', 'ink', 'dxm', 'dxx', 'd2', 'jin', 'jout', 'sin', 'sout', 'cdist', 'cbad', 'colr', 'out', 'xsup', 'xhit', 'xov', 'cross']
DD = ['len', 'sup', 'supw', 'fam', 'ovs', 'ovv', 'ink', 'd2', 'cdist', 'anym', 'xsup', 'sin', 'sout', 'out']
COLS = [a + s for a in 'AB' for s in S1] + ['D_' + s for s in DD] + ['null', 'ext', 'rows', 'r0', 'r1', 'top', 'bot', 'sep', 'sepx', 'sgn', 'vote', 'n_mem', 'n_ext', 'kind', 'W', 'nref', 'refsat', 'refd2', 'refdx', 'refink', 'refw', 'agree_all', 'baseok', 'ncl', 'frac', 'Ard2', 'Brd2', 'Ardx', 'Brdx', 'Arink', 'Brink']
IX = [S1.index(s) for s in DD]
XC = [c for c in COLS if c[1:] in ('xsup', 'xhit', 'xov') or c in ('D_xsup', 'ext', 'n_ext')]      # 別モデルが要る特徴


def window(cl, M, im, kind, jm, meds, need, ex=None, fam=2):
    """relink.window と同じ。ex: 別モデルごとの [(cls, 線)] のリスト"""
    W = im.shape[1]; dark = im.min(2) < 150; O = [[] for _ in range(M)]; out = {}; E = len(ex) if ex else 0
    for c in cl:
        for m, s, g in c:
            if s >= .5: O[m].append(g)
    XL = [[np.asarray(g, np.float64) for c, g in x if c >= .3] for x in (ex or [])]
    for k in need:
        c = cl[k]; base, vote = meds[k]; L = [np.asarray(t[2], np.float64) for t in c]; mem = np.array([t[0] for t in c]); w = np.array([t[1] for t in c], float); n = len(c); b = int(np.argmax([t[2] is base for t in c]))
        for x in XL:
            d = [gdice(L[b], g, 4.0, True) for g in x]
            if d and max(d) >= .5: L.append(x[int(np.argmax(d))])
        t_ = len(L); ne = t_ - n
        if t_ < 2: continue
        oth = [(np.asarray(g, np.float64), v) for j, (g, v) in enumerate(meds) if j != k and v >= .2]; X = []
        for a, g in enumerate(L):
            J, F = jfeats(g, vote, O, dark, W, kind)
            if len(J): F[:, 4] *= 4 / M
            X.append(Line(g, J[predict(jm, F) < .4].tolist() if len(J) else []))
        N = np.ones((t_, t_, 800), bool)
        for a in range(t_):
            for e in range(t_):
                if a != e: N[a, e] = near(L[a], L[e], 3.0)
        cs = [colors(im, g) for g in L]; agree = (N[b, :n].mean(0) >= .99) & np.isfinite(L[b]); ref = cs[b][0][agree & cs[b][1]]; nref = len(ref); rc = np.median(ref, 0) if nref >= 20 else np.zeros(3); sat = rc.max() - rc.min(); ra = agree if agree.sum() >= 40 else np.isfinite(L[b]); xr = L[b][ra]; lo, hi = np.percentile(xr, [2, 98]) if len(xr) else (0, W); dx_ = np.nan_to_num(np.abs(np.diff(L[b]))); rdx = np.minimum(dx_, 60)[ra[:-1]].mean() if ra[:-1].any() else 0; v2 = np.r_[0, np.nan_to_num(np.minimum(np.abs(L[b][2:] - 2 * L[b][1:-1] + L[b][:-2]), 40)), 0]; rd2 = v2[ra].mean() if ra.any() else 0; rink = cs[b][1][ra].mean() if ra.any() else 0
        fams = mem // fam; nf = max(1, M // fam)
        for a, (l, g) in enumerate(zip(X, L)):
            l.add('sup', N[a, :n].sum(0) / M); l.add('supw', (N[a, :n] * w[:, None]).sum(0) / M); l.add('fam', sum(N[a, :n][fams == f].any(0) for f in np.unique(fams)) / nf); l.add('xsup', N[a, n:].sum(0) / max(1, E)); ov = np.zeros(800); ow = np.zeros(800); on = np.zeros(800); xo = np.zeros(800)
            for o, v in oth:
                d = np.abs(o - g); d = d[np.isfinite(d)]
                if len(d) < 3 or d.min() > 40: continue
                h = near(g, o, 4.0); ow = np.maximum(ow, h * v); ov = np.maximum(ov, h & (v >= .5)); on = on + (h & (v >= .5))
            for x in XL:                                   # 別モデルのどれかの線が (この線と同じ曲線でなくても) 通っているか
                h = np.zeros(800, bool)
                for q in x:
                    d = np.abs(q - g)
                    if np.nanmin(np.where(np.isfinite(d), d, 1e9)) <= 4: h |= near(g, q, 4.0)
                xo += h / max(1, E)
            l.add('ovs', ov * 1.0); l.add('ovv', ow); l.add('ovn', on * 1.0); l.add('xov', xo); C, ink = cs[a]; l.add('ink', ink * 1.0); dc = np.abs(C - rc).max(1) if nref >= 20 else np.zeros(800); l.add('cdist', np.where(ink, np.minimum(dc, 150), 0)); l.add('cbad', (ink & (dc > 50)) * 1.0); l.add('colr', ink * (C.max(1) - C.min(1)) * 1.0); l.add('out', np.nan_to_num(np.clip(np.maximum(lo - g, g - hi), 0, 200)))
        g0 = L[b]
        def slope(g, r, s):                                # 行 r の手前 (s=-1) / 後ろ (s=1) の 4 行の傾き
            q = g[max(0, r - 5):r] if s < 0 else g[r:r + 5]; q = q[np.isfinite(q)]; return (q[-1] - q[0]) / (len(q) - 1) if len(q) > 1 else 0.0
        def side(l, a, r0, r1):
            s0, s1 = max(0, r0 - 1), min(799, r1); L_ = l.cl[s1] - l.cl[s0]; d = l.d[s0:s1]
            if L_ <= 0: return [0.0] * len(S1)
            h = N[a, :, r0:r1].mean(1); g = l.g; nn = lambda v: float(np.nan_to_num(v, nan=-1)); ji = nn(abs(g[r0] - g[r0 - 1])) if r0 > 0 else 0; jo = nn(abs(g[r1] - g[r1 - 1])) if r1 < 800 else 0; si = nn(abs(slope(g0, r0, -1) - (g[r0] - g[r0 - 1]))) if r0 > 1 else 0; so = nn(abs(slope(g0, r1, 1) - (g[r1] - g[r1 - 1]))) if r1 < 799 else 0; hh = (h[:n] >= .8)
            df = np.nan_to_num(g[r0:r1] - g0[r0:r1]); return [L_, l.fin[s0:s1].mean(), l.m('sup', s0, s1), l.m('supw', s0, s1), l.m('fam', s0, s1), hh.sum() / M, (w * hh).sum() / M, l.m('ovs', s0, s1), l.m('ovv', s0, s1), l.m('ovn', s0, s1), l.m('ink', s0, s1), d.mean(), d.max(), l.m('d2', s0, s1, False), ji, jo, si, so, l.m('cdist', s0, s1), l.m('cbad', s0, s1), l.m('colr', s0, s1), l.m('out', s0, s1), l.m('xsup', s0, s1), (h[n:] >= .8).sum() / max(1, E), l.m('xov', s0, s1), (np.diff(np.sign(df)) != 0).sum()]
        R, Q = [], []; tot = max(1., X[b].cl[-1]); ag = agree.mean(); seen = []; alts = []
        def add(a, r0, r1):
            A = side(X[b], b, r0, r1); B = side(X[a], a, r0, r1) if a >= 0 else [0.0] * len(S1); sd = (L[a][r0:r1] - g0[r0:r1]) if a >= 0 else np.zeros(1); sd = sd[np.isfinite(sd)]; dx = np.abs(sd); z = lambda Y, s: Y[S1.index(s)]
            R.append(A + B + [B[i] - A[i] for i in IX] + [a < 0, a >= n, r1 - r0, r0, r1, r0 == 0, r1 >= 799, dx.mean() if len(dx) else -1, dx.max() if len(dx) else -1, sd.mean() if len(sd) else 0, vote, n / M, ne / max(1, E), kind, W, nref, sat, rd2, rdx, rink, hi - lo, ag, np.isfinite(g0).mean(), len(cl), A[0] / tot, z(A, 'd2') - rd2, z(B, 'd2') - rd2, z(A, 'dxm') - rdx, z(B, 'dxm') - rdx, z(A, 'ink') - rink, z(B, 'ink') - rink]); Q.append((r0, r1, a))
        for a in range(t_):
            if a == b: continue
            for r0, r1 in segs(g0, L[a], N[b, a], N[a, b]):
                if any(abs(r0 - u) <= 2 and abs(r1 - v) <= 2 and N[a, q, r0:r1].mean() > .95 and N[q, a, r0:r1].mean() > .95 for u, v, q in alts): continue
                alts.append((r0, r1, a)); add(a, r0, r1)
                if not any(abs(r0 - u) <= 4 and abs(r1 - v) <= 4 for u, v in seen): seen.append((r0, r1)); np.isfinite(g0[r0:r1]).any() and add(-1, r0, r1)
        out[k] = (np.array(R, np.float32).reshape(-1, len(COLS)), Q, X, b)
    return out

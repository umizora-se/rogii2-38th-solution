"""4px の許容を使った「中間への寄せ」。採用した線の各行で、近く (D px 以内) を並んで走る別の位置 (同じ線を追ったメンバーの線 / 別の候補) があれば、
両端の中間に置く (両方から D/2 px 以内 = どちらが正解でも当たり)。CPU のみ。
usage: python3 eda/hedge.py <lines.pkl> <出力 lines.pkl> <D> <src=m|c|mc> [票の下限=0.2] [平滑の行数=0]
  m: メンバーの線だけ / c: 別の候補だけ / mc: 両方"""
import sys, pickle, numpy as np
src, dst, D, SRC = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]; VMIN = float(sys.argv[5]) if len(sys.argv) > 5 else .2; SM = int(sys.argv[6]) if len(sys.argv) > 6 else 0
import os, warnings; warnings.simplefilter('ignore'); MODE = os.environ.get('MODE', 'mid'); CAP = float(os.environ.get('CAP', 0)); R = pickle.load(open(src, 'rb')); out = {}; st = np.zeros(3)
EX = [m for m in os.environ.get('EXTRA', '').split(',') if m]; PART = os.environ.get('PART', 'b12'); CD = 'subs/cache' if PART == 'test' else f'subs/cache_{PART}'; DM = float(os.environ.get('DICE', .5))
def dice(a, b, tol=3.0):
    both = np.isfinite(a) & np.isfinite(b); return 2 * ((np.abs(a - b) <= tol) & both).sum() / max(1, np.isfinite(a).sum() + np.isfinite(b).sum())
PS = None; PLO = float(os.environ.get('PLO', .3)); PHI = float(os.environ.get('PHI', 1))
if os.environ.get('PSEL'):                      # PSEL: 採点モデルの確率の表。別の候補は、確率が PLO〜PHI のものだけ使う
    import pandas as pd; _c = pickle.load(open(os.environ['PSEL'], 'rb')); PS = dict(zip(zip(_c.id, _c.wi, _c.k), _c.p))
for i, w in R.items():
    o = []; EW = [{x[0]: x[1] for x in pickle.load(open(f'{CD}/{m}/{i}.pkl', 'rb'))} for m in EX]            # EXTRA: 別のモデルの線も、同じ線を追っていれば (一致度 DICE 以上) 位置の候補に加える
    for wi, y0, L, C in w:
        G = {k: np.asarray(g, np.float64) for k, v, g in C if v >= VMIN and (PS is None or PLO <= PS.get((i, wi, k), 0) <= PHI)}; nl = []
        for q in L:
            k, v, g, mem = q[0], q[1], np.asarray(q[2], np.float64), q[3]; alts = ([np.asarray(m, np.float64) for m in mem] if 'm' in SRC else []) + ([a for kk, a in G.items() if kk != k] if 'c' in SRC else [])
            for ew in EW:
                cs = [(dice(g, np.asarray(e, np.float64)), n) for n, (c, e) in enumerate(ew.get(y0, [])) if c >= .3]
                if cs and max(cs)[0] >= DM: alts.append(np.asarray(ew[y0][max(cs)[1]][1], np.float64))
            lo, hi = g.copy(), g.copy()
            for a in alts:
                d = a - g; ok = np.isfinite(d) & (np.abs(d) <= D)
                lo = np.where(ok & (a < lo), a, lo); hi = np.where(ok & (a > hi), a, hi)
            ok = np.isfinite(g) & (hi - lo <= D) & (hi - lo > 0); new = np.where(ok, (lo + hi) / 2, g)
            if MODE != 'mid' and alts:                                    # mean / med: D px 以内のメンバーの平均・中央値 (自分を含む)
                A = np.stack([g] + alts); A = np.where(np.abs(A - g) <= D, A, np.nan); new = np.where(np.isfinite(g), (np.nanmean if MODE == 'mean' else np.nanmedian)(A, 0), g); ok = np.isfinite(g)
            if MODE == 'mid' and CAP > 0: new = np.where(np.isfinite(g), g + np.clip(new - g, -CAP, CAP), g)       # 動かす量の上限
            if SM > 1:
                off = np.where(np.isfinite(g), new - g, 0); off = np.convolve(off, np.ones(SM) / SM, 'same'); new = np.where(np.isfinite(g), g + off, g)
            st += [np.isfinite(g).sum(), ok.sum(), (np.abs(new - g) > 1)[np.isfinite(g)].sum()]; nl.append((k, v, new.astype(np.float32), mem))
        o.append((wi, y0, nl, C))
    out[i] = o
pickle.dump(out, open(dst, 'wb'), protocol=4); print(f'D {D} {SRC} 行 {int(st[0])} 寄せた行 {st[1] / st[0]:.4f} 1px 超動いた行 {st[2] / st[0]:.4f}')

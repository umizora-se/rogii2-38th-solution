"""提出ファイルの作成 (採点モデル第 2 版 + つなぎ直し第 2 版 + 帯による位置の直し src/trace.py)。
usage: PART=test|b12 MEMBERS=<主力> OUT=runs/cand2_xx EXTRAS=<別モデル> python3 src/submit_trace.py lines            # CPU: つなぎ直し後の線を OUT/lines_<part>.pkl に保存
       PART=.. OUT=.. python3 src/submit_trace.py trace runs/trace_r34 [lam=1] [stay=0]                          # GPU: 直した線を OUT/traced_<part>.pkl に保存
       PART=.. MEMBERS=.. OUT=.. EXTRAS=.. python3 src/submit_trace.py write subs/<名前> [--plain]                    # CPU: 折れ線にして保存 (b12 は採点も)。--plain は直す前の線"""
import sys, os, pickle, zipfile, time
sys.path[:0] = ['src', 'data', 'eda']
import numpy as np, pandas as pd
OUT = os.environ['OUT']; PART = os.environ.get('PART', 'test'); MODE = sys.argv[1]; CD = 'subs/cache' if PART == 'test' else f'subs/cache_{PART}'; NP = int(os.environ.get('NP', 9)); f32 = lambda g: np.asarray(g, np.float32)


def paths():
    if PART == 'test': from predict_test import find_tif; ids = pd.read_csv('data/sample_submission.csv', dtype=str).id.tolist(); return {i: find_tif(i) for i in ids}
    from data import well_list; return {w[0]: w[2] for w in well_list([PART])}


if MODE in ('lines', 'write'):
    from multiprocessing import Pool
    _av, sys.argv = sys.argv, sys.argv[:2]
    from submit_relink import *
    sys.argv = _av
    TH = float(os.environ.get('RTH', TH))          # つなぎ直しの閾値 (既定 0.0005)

SEG = pickle.load(open(os.environ['SEGPKL'], 'rb')) if os.environ.get('SEGPKL') and MODE == 'lines' else None


def lines(a):
    i, path, sel = a; mw = [pickle.load(open(f'{CD}/{m}/{i}.pkl', 'rb')) for m in M]; ew = [pickle.load(open(f'{CD}/{m}/{i}.pkl', 'rb')) for m in EM]; rd = TiffRows(path); kd = KIND[I[i]]; out = []
    for wi, ks in sel.items():
        ws = [m[wi] for m in mw]; y0 = ws[0][0]; cl = clusters_of([w[1] for w in ws]); meds = [(medoid(c)[0], sum(t[1] for t in c) / len(M)) for c in cl]; im = rd.read(y0, y0 + 1600); R = window(cl, len(M), im, kd, MS, meds, ks, [x[wi][1] for x in ew] if ew else None); L = []
        for k in ks:
            g, v = meds[k]; F, Q, X, b = R.get(k, (np.zeros((0, 1)), [], [], 0))
            if len(F) and SEG is not None:          # 画素の特徴で補正した見込み (eda/seg_stack.py)。区間の数が食い違えば止める
                gain = SEG[i, wi, k]; assert len(gain) == len(F), (i, wi, k, len(gain), len(F)); g, _ = splice(g, Q, gain, [x.g for x in X], TH)
            elif len(F): gain = np.mean([m.predict(F[:, IXC], num_threads=1) for m in ms], 0) * (F[:, iA] + F[:, iB]) / max(1, 2 * X[b].cl[-1]); g, _ = splice(g, Q, gain, [x.g for x in X], TH)
            L.append((k, v, f32(g), [f32(t[2]) for t in cl[k]]))
        out.append((wi, y0, L, [(k, v, f32(g)) for k, (g, v) in enumerate(meds) if v >= .2]))
    rd.close(); return i, out


def split_poly(p, cuts, tol=100):
    """折れ線を、継ぎ目の行で別々の線に分ける。cuts: [(行, x または None)]。x があれば、その近くを通る線だけ分ける"""
    out = [p]
    for r, x, *tl in sorted(cuts, key=lambda c: c[0]):
        nxt = []; tol = tl[0] if tl else tol
        for q in out:
            up = [t for t in q if t is not None and t[1] < r]; dn = [t for t in q if t is not None and t[1] >= r]
            if len(up) < 2 or len(dn) < 2 or (x is not None and abs(up[-1][0] - x) > tol and abs(dn[0][0] - x) > tol): nxt.append(q); continue
            k = max(j for j, t in enumerate(q) if t is not None and t[1] < r); a, b = q[:k + 1], q[k + 1:]
            while b and b[0] is None: b = b[1:]
            nxt += [a, b]
        out = nxt
    return [q for q in out if sum(t is not None for t in q) >= 2]


SPL = pickle.load(open(os.environ['SPLIT'], 'rb')) if os.environ.get('SPLIT') else {}


def write(a):
    i, path, W_ = a; mw = [pickle.load(open(f'{CD}/{m}/{i}.pkl', 'rb')) for m in M]; rd = TiffRows(path); kd = KIND[I[i]]; P = []
    for wi, y0, L in W_:
        O = [[g for c, g in m[wi][1] if c >= .5] for m in mw]; dark = rd.read(y0, y0 + 1600).min(2) < 150
        for k, v, g in L:
            p = final(np.asarray(g, np.float64), v, O, dark, rd.W, kd, y0)
            if p: P += split_poly(p, SPL.get(i, {}).get(y0, [])) if SPL else [p]
    rd.close(); return i, to_json(thin_rdp(pack(P), 1.0))


class LineDS:
    """窓ごとに帯を作る"""
    def __init__(s, L, P): s.it = [(i, j, P[i]) for i, w in L.items() for j in range(len(w))]; s.L = L; s.rd = (None, None)
    def __len__(s): return len(s.it)
    def __getitem__(s, n):
        from trace import strips, center, TiffRows
        i, j, p = s.it[n]; wi, y0, L, A = s.L[i][j]
        if s.rd[0] != i: s.rd[1] and s.rd[1].close(); s.rd = (i, TiffRows(p))
        im = s.rd[1].read(y0, y0 + 1600); L = [q for q in L if np.isfinite(q[2]).sum() >= 20]
        if not L: return None
        C = np.stack([center(q[2]) for q in L]); nm = int(os.environ.get('NMEM', 4)); S = strips(im, C, np.stack([np.isfinite(q[2]) for q in L]), [[(m, 1 / nm) for m in q[3]] for q in L], [[(g, v) for k, v, g in A if k != q[0]] for q in L]); return n, S, C, np.stack([q[2] for q in L]), [q[0] for q in L]


if __name__ == '__main__':
    P = paths()
    if MODE == 'lines':
        te = choose(pickle.load(open(f'{OUT}/{PART}.pkl', 'rb'))[0])
        if os.environ.get('SELPKL'): u = pd.read_pickle(os.environ['SELPKL']); u = set(zip(u.id, u.wi, u.k)); b = te.use.copy(); te['use'] = [t in u for t in zip(te.id, te.wi, te.k)]; print('SELPKL: 選び直し', int(b.sum()), '->', int(te.use.sum()), '違い', int((b != te.use).sum()), flush=True)      # 別の採点で選んだ線 (id, wi, k) に差し替える
        d = te[te.use]; jobs = [(i, P[i], {wi: e.k.tolist() for wi, e in g.groupby('wi')}) for i, g in d.groupby('id')]; print('candidates', len(te), 'used', len(d), flush=True)
        with Pool(NP, maxtasksperchild=20) as p: R = dict(p.imap_unordered(lines, jobs, chunksize=2))
        pickle.dump(R, open(f'{OUT}/lines_{PART}.pkl', 'wb'), protocol=4); print('LINES', len(R), time.strftime('%H:%M'), flush=True)
    elif MODE == 'trace':
        import torch; from trace import Net, predict, decode
        R = pickle.load(open(f'{OUT}/lines_{PART}.pkl', 'rb')); lam = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; stay = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('MEMFRAC', .25))); nets = []
        for q in sys.argv[2].split(','): n = Net(os.environ.get('ENC', 'resnet34')); n.load_state_dict(torch.load(f'{q}/last.pt', map_location='cpu')); nets.append(n.cuda().eval().to(memory_format=torch.channels_last))
        ds = LineDS(R, P); new = {}; t0 = time.time(); nc = 0; nl = 0
        for b, B in enumerate(torch.utils.data.DataLoader(ds, 8, num_workers=int(os.environ.get('NW', 6)), collate_fn=lambda b: [x for x in b if x is not None])):
            if not B: continue
            S = torch.from_numpy(np.concatenate([x[1] for x in B])); p = np.concatenate([np.mean([predict(n, S[q:q + 32].cuda(), 'cuda') for n in nets], 0) for q in range(0, len(S), 32)]); C = np.concatenate([x[2] for x in B]); G = np.concatenate([x[3] for x in B]); own = np.isfinite(G); o, _ = decode(p, C, own, lam, stay); N = np.where(own, np.where(np.abs(o) <= 1, G, C + o), np.nan).astype(np.float32); nc += int((np.abs(o) > 3)[own].sum()); nl += int(own.sum()); s = 0
            for x in B:
                i, j, _ = ds.it[x[0]]
                for q, k in enumerate(x[4]): new[i, R[i][j][0], k] = N[s + q]
                s += len(x[4])
            if b % 500 == 0: print(b * 8, len(ds), f'{time.time() - t0:.0f}s 動いた行 {nc / max(1, nl):.4f}', flush=True)
        pickle.dump(new, open(f'{OUT}/traced_{PART}.pkl', 'wb'), protocol=4); print('TRACED', len(new), f'動いた行 {nc / max(1, nl):.4f}', time.strftime('%H:%M'), flush=True)
    else:
        name = sys.argv[2]; R = pickle.load(open(f'{OUT}/lines_{PART}.pkl', 'rb')); new = {} if '--plain' in sys.argv else pickle.load(open(f'{OUT}/traced_{PART}.pkl', 'rb')); AD = pickle.load(open(os.environ['ADD'], 'rb')) if os.environ.get('ADD') else {}; jobs = [(i, P[i], [(wi, y0, [(k, v, new.get((i, wi, k), g)) for k, v, g, _ in L] + [(k, v, g) for k, v, g in C if k in AD.get(i, {}).get(y0, ())]) for wi, y0, L, C in w]) for i, w in R.items()]   # ADD: 候補から足す線 {id: {y0: [k]}}
        with Pool(NP, maxtasksperchild=20) as p: Z = dict(p.imap_unordered(write, jobs, chunksize=2))
        ids = [i for i in P if PART == 'test' or i in Z]; df = pd.DataFrame({'id': ids, 'curves': [Z.get(i, '[]') for i in ids]}); os.makedirs(name, exist_ok=True)
        with zipfile.ZipFile(f'{name}/submission.csv.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z: z.writestr('submission.csv', df.to_csv(index=False))
        print('wrote', name, len(df), 'empty', int((df.curves == '[]').sum()), flush=True)
        if PART != 'test':
            sol = pd.read_csv(f'data/train_curves_{PART}.csv', dtype={'id': str}, usecols=['id', 'curves', 'zone']).set_index('id'); PC = lambda c: metric._parse_curves(c, ValueError, 'x'); s = {}
            for i, c in zip(df.id, df.curves):
                r = metric.score_well(PC(sol.curves[i]), PC(c), metric._parse_zone(sol.zone[i]), details=True, chunk=1600)
                if r is not None: s[i] = r[0]
            s = pd.Series(s); k = I.reindex(s.index); J = pd.read_csv('runs/img_info.csv', dtype={'id': str}); TS = J[J.part == 'test'].photo.value_counts(normalize=True); w = k.map(TS / k.value_counts(normalize=True)); s.to_csv(f'{name}/score.csv'); print(PART, len(s), 'wells all', round(s.mean(), 4), 'testmix', round((s * w).mean(), 4), time.strftime('%H:%M'))

"""最後の窓に画像が少ししか無い坑井 (残り --rem 行以下) で、画像の下端に合わせた窓 (最後の 1,600 行) を推論し直す。
最後の窓の入力がほぼ白紙になり、学習で見ていない形になるのを避けるため。保存先は <cache>_tail/<メンバー>/<id>.pkl = (窓の先頭の行, [(cls, 線[800])])
usage: python3 src/cache_tail.py [--part b12] --rem 400 --mem_frac .3 --members <重み>:<指定> ..."""
import os, sys, time, argparse, pickle, functools, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
import evaluate
from cache_test import tag, load, find_tif, TiffRows, set_img_bn, raw_outputs, window_candidates, ROOT


class ShiftRows:
    """画像の off 行目を先頭として読む"""
    def __init__(self, off, path): self.r = TiffRows(path); self.off = off; self.H = self.r.H - off; self.W = self.r.W
    def read(self, a, b): return self.r.read(a + self.off, b + self.off)
    def close(self): self.r.close()


def tail_of(H, rem):
    """(最後の窓の番号, 下端に合わせた窓の先頭の行)。対象外なら None。先頭は偶数行 (線の行を 2 行おきでそろえるため)"""
    n = (H - 1) // 1600
    return (n, (H - 1600 + 1) // 2 * 2) if n >= 1 and H - 1600 * n <= rem else None


def main():
    a = argparse.ArgumentParser(); a.add_argument('--members', nargs='+', required=True); a.add_argument('--cache', default='subs/cache'); a.add_argument('--part', default=''); a.add_argument('--rem', type=int, default=400)
    a.add_argument('--t_ex', type=float, default=0.7); a.add_argument('--mem_frac', type=float, default=0.3); a.add_argument('--tile', type=int, default=1536); args = a.parse_args()
    if args.part and args.cache == 'subs/cache': args.cache = f'subs/cache_{args.part}'
    args.cache += '_tail'; dev = torch.device('cuda'); torch.cuda.set_per_process_memory_fraction(args.mem_frac); models, members = {}, []
    for spec in args.members:
        ck, _, flag = spec.partition(':')
        if ck not in models: models[ck] = load(ck, dev); models[ck][0].prune = .05
        d = os.path.join(args.cache, tag(spec)); os.makedirs(d, exist_ok=True); fl = flag.split(':') if flag else []; members.append((ck, 'flip' in fl, d, 'in' in fl, 'pi' in fl, 'vt' in fl))
    if args.part:
        from data import well_list
        paths = {w[0]: w[2] for w in well_list([args.part])}
    else: paths = {i: find_tif(i) for i in pd.read_csv(os.path.join(ROOT, 'sample_submission.csv'), dtype=str).id.tolist()}
    t0 = time.time(); nw = 0; fails = 0
    for i, p in paths.items():
        r = TiffRows(p); H = r.H; r.close(); t = tail_of(H, args.rem)
        if t is None: continue
        nw += 1; off = t[1]
        for ck, flip, d, inorm, pi, vt in members:
            f = os.path.join(d, f'{i}.pkl')
            if os.path.exists(f): continue
            evaluate.TiffRows = functools.partial(ShiftRows, off); m, cfg = models[ck]; set_img_bn(m, inorm); evaluate.VT = vt
            if m.proto: m.p_it, m.p_s = (3, 3.0) if pi else (cfg.get('proto_it', 1), 1.0)
            try: raw = raw_outputs(m, p, dev, [(0, 1600)], batch=1, max_w=cfg.get('max_w', 2048), hflip=flip, tile=args.tile, pad_to=max(1536, cfg.get('W') or 0) if inorm else 0)
            except Exception as e: torch.cuda.empty_cache(); fails += 1; print('FAIL', i, d, repr(e)[:120], flush=True); continue
            finally: evaluate.TiffRows = TiffRows
            assert len(raw) == 1 and raw[0]['y0'] == 0
            with open(f + '.tmp', 'wb') as fh: pickle.dump((off, [(c, g.astype('float32')) for c, g in window_candidates(raw[0], args.t_ex)]), fh, protocol=4)
            os.replace(f + '.tmp', f)
        if nw % 20 == 0: print(nw, f'{time.time() - t0:.0f}s', flush=True)
    print(f'TAIL CACHE DONE wells={nw} fails={fails}', flush=True)
    if fails:
        raise SystemExit(f'{fails} predictions failed')


if __name__ == '__main__':
    main()

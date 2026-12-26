"""テスト坑井の曲線候補をメンバー（モデル × 左右反転）ごとに保存する。融合の組み合わせやしきい値を変えるたびに推論し直さないため。
usage: python3 src/cache_test.py --members runs/a/best.pt runs/a/best.pt:flip ...   -> subs/cache/<run>[_flip]/<id>.pkl"""
import os, sys, json, time, argparse, pickle, functools, zlib, cv2, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from data import ROOT
import evaluate
from evaluate import raw_outputs
from ensemble import window_candidates
from predict_ensemble import load
from predict_test import find_tif
from tiffwin import TiffRows
from bnimg import set_img_bn


def tag(spec):
    ck, _, flag = spec.partition(':')
    fl = flag.split(':') if flag else []
    return os.path.basename(os.path.dirname(ck)) + ('_flip' if 'flip' in fl else '') + ('_in' if 'in' in fl else '') + ('_pi' if 'pi' in fl else '') + ('_vt' if 'vt' in fl else '') + ''.join('_' + f for f in fl if f.startswith('hs'))


NARROW = 1200


class ScaledRows:
    """画像を横に s 倍して読む。幅の狭い坑井は線が細く、学習の大半を占める幅 1700px の坑井と見え方が違うため"""
    def __init__(self, s, path): self.r = TiffRows(path); self.H = self.r.H; self.W = int(round(self.r.W * s))
    def read(self, a, b): return cv2.resize(self.r.read(a, b), (self.W, b - a), interpolation=cv2.INTER_LINEAR)
    def close(self): self.r.close()


def aux_lines(w, t_ex, min_rows=40, G=800):
    """window_candidates と同じ順の線について、行ごとの確信度・存在確率 (0..255) と、2 番目の山の位置 (0.03 以上の所だけ、無ければ -1)・高さ"""
    s = w.get('stride', 2) * w['scale']; out = []
    for k in range(len(w['cls'])):
        if w['cls'][k] < 0.05: continue
        rows = np.flatnonzero(w['ex'][k] > t_ex)
        if len(rows) * s < min_rows: continue
        a = np.zeros((4, G), np.int16); i = ((rows * s) // 2).clip(0, G - 1); a[0, i] = np.round(w['pk'][k, rows] * 255); a[1, i] = np.round(w['ex'][k, rows].astype(np.float32) * 255); p = w['p2'][k, rows]; a[2, i] = np.where(p >= .03, np.round(w['x2'][k, rows]), -1); a[3, i] = np.round(p * 255); out.append(a)
    return np.stack(out) if out else np.zeros((0, 4, G), np.int16)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--members', nargs='+', required=True); a.add_argument('--cache', default='subs/cache')
    a.add_argument('--t_ex', type=float, default=0.7); a.add_argument('--batch', type=int, default=2); a.add_argument('--mem_frac', type=float, default=0.85); a.add_argument('--part', default='', help='学習用バッチ（例 b12）の坑井を対象にする。保存先は subs/cache_<part>')
    a.add_argument('--tile', type=int, default=1536, help='幅が max_w を超える坑井は縮小せず、この幅の横タイルで推論（0 で無効）')
    args = a.parse_args()
    if args.part and args.cache == 'subs/cache': args.cache = f'subs/cache_{args.part}'
    dev = torch.device('cuda'); torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    models, members = {}, []
    for spec in args.members:
        ck, _, flag = spec.partition(':')
        if ck not in models: models[ck] = load(ck, dev); models[ck][0].prune = .05
        d = os.path.join(args.cache, tag(spec)); os.makedirs(d, exist_ok=True); fl = flag.split(':') if flag else []; members.append((ck, 'flip' in fl, d, float(next((f[2:] for f in fl if f.startswith('hs')), 1)), 'in' in fl, 'pi' in fl, 'vt' in fl))      # vt: 縦のつながりを考えて位置を決める (+0.003)。pi: 目印による予測し直しを 3 回・強さ 3 倍にする (b12 の単体で +0.005)。in: BatchNorm を学習時と同じ画像ごとの統計で計算し、幅 1536px まで白で埋める
    ids = pd.read_csv(os.path.join(ROOT, 'sample_submission.csv'), dtype=str).id.tolist()
    paths = None
    if args.part:
        from data import well_list
        wl = well_list([args.part]); ids = [w[0] for w in wl]; paths = {w[0]: w[2] for w in wl}
    import random; random.Random(0).shuffle(ids); ids = ids[::-1] if os.environ.get('REV') else ids                             # 途中でも偏りなく評価できるように
    t0, fails = time.time(), 0
    for n, i in enumerate(ids):
        p = paths[i] if paths else find_tif(i); H = None
        for ck, flip, d, hs, inorm, pi, vt in members:
            f = os.path.join(d, f'{i}.pkl')
            if os.path.exists(f): continue
            if H is None: _r = TiffRows(p); H, W = _r.H, _r.W; _r.close()
            if hs != 1 and W > NARROW: continue                                   # 横の拡大は、幅の狭い坑井だけに使う
            evaluate.TiffRows = functools.partial(ScaledRows, hs) if hs != 1 else TiffRows
            m, cfg = models[ck]; set_img_bn(m, inorm)
            evaluate.VT = vt
            if m.proto: m.p_it, m.p_s = (3, 3.0) if pi else (cfg.get('proto_it', 1), 1.0)
            for attempt in range(3):
                try:
                    raw = raw_outputs(m, p, dev, [(0, H)], batch=args.batch, max_w=cfg.get('max_w', 2048), hflip=flip, tile=args.tile, pad_to=max(1536, cfg.get('W') or 0) if inorm else 0); break
                except Exception as e:
                    torch.cuda.empty_cache(); time.sleep(5); raw = None
                    if attempt == 2: fails += 1; print('FAIL', i, d, repr(e)[:120], flush=True)
            if raw is None: continue
            out = [(w['y0'], [(c, (g if hs == 1 else (g + 0.5) / hs - 0.5).astype('float32')) for c, g in window_candidates(w, args.t_ex)]) for w in raw]
            if hs == 1: os.makedirs(d + '_aux', exist_ok=True); open(os.path.join(d + '_aux', f'{i}.z'), 'wb').write(zlib.compress(pickle.dumps([aux_lines(w, args.t_ex) for w in raw], protocol=4), 3))
            with open(f + '.tmp', 'wb') as fh: pickle.dump(out, fh, protocol=4)
            os.replace(f + '.tmp', f)
        if (n + 1) % 50 == 0: print(f'{n + 1}/{len(ids)} {time.time() - t0:.0f}s fails={fails}', flush=True)
    print(f'CACHE DONE fails={fails}', flush=True)
    if fails:
        raise SystemExit(f'{fails} predictions failed')


if __name__ == '__main__':
    main()

"""採点モデル（票＋候補の形の特徴、位置の特徴なし）を b12 全坑井で学習し、テストの融合候補に当てて提出ファイルを作る。
score = mix * p + (1 - mix) * vote で足切り。usage: python3 src/rescore_submit.py --out subs/x --t 0.45 --mix 0.5"""
import os, sys, json, pickle, argparse, zipfile, numpy as np, pandas as pd, lightgbm as lgb, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, 'eda')
from data import ROOT
from rescore import clusters_of, feats
from ensemble import to_polylines
from infer import pack, to_json
from predict_test import validate_row, find_tif
from thin import thin_rdp
MEM = ['r34_w1536_ft', 'cnxt_w1536_ft', 'cnxt_w1536_ft_s7', 'r34_w1536_ft_flip', 'cnxt_w1536_ft_flip', 'cnxt_w1536_ft_s7_flip']


def width(i):
    import tifffile
    p = find_tif(i)
    try: return tifffile.TiffFile(p).pages[0].shape[1]
    except Exception:
        from PIL import Image; Image.MAX_IMAGE_PIXELS = None; return Image.open(p).size[0]


def _init(mem):
    global MEM
    MEM = mem


def one(i):
    """特徴量だけを作る（LightGBM は fork した子で動かすと固まるので、予測は親で行う）。"""
    wins = [pickle.load(open(os.path.join('subs/cache', m, f'{i}.pkl'), 'rb')) for m in MEM]
    W = width(i); out = []
    for ws in zip(*wins):
        y0 = ws[0][0]; cl = clusters_of([w[1] for w in ws]); rows, grids = feats(cl, len(MEM), W)
        if rows: out.append((y0, rows, grids))
    return out


def main():
    a = argparse.ArgumentParser(); a.add_argument('--out', required=True); a.add_argument('--t', type=float, default=0.45); a.add_argument('--mix', type=float, default=0.5); a.add_argument('--members', nargs='+', default=None); a.add_argument('--feats', default='runs/rescore/feats.pkl')
    args = a.parse_args(); os.makedirs(args.out, exist_ok=True)
    global MEM
    if args.members: MEM = args.members
    df = pd.read_pickle(args.feats); tr = df[df.label >= 0]
    fc = [c for c in df.columns if c not in ('id', 'y0', 'k', 'label', 'f', 'x_mean', 'W', 'x_std', 'x_rng')]
    models = []
    for seed in range(5):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=2)
        m.fit(tr[fc], tr.label); models.append(m)
    ids = pd.read_csv(os.path.join(ROOT, 'sample_submission.csv'), dtype=str).id.tolist()
    with mp.get_context('spawn').Pool(8, initializer=_init, initargs=(MEM,)) as pool: F = pool.map(one, ids, chunksize=4)
    print('features done', flush=True)
    allrows = [r for f in F for _, rs, _ in f for r in rs]
    X = pd.DataFrame(allrows)[fc]; p = np.mean([m.predict_proba(X)[:, 1] for m in models], 0)
    sc = args.mix * p + (1 - args.mix) * X.vote.values
    rows, k = [], 0
    for f in F:
        pieces = []
        for y0, rs, grids in f:
            pieces += to_polylines([(float(v), g) for v, g in zip(sc[k:k + len(rs)], grids)], y0, args.t); k += len(rs)
        cell = to_json(thin_rdp(pack(pieces), 1.0)); validate_row(cell); rows.append(cell)
    zp = os.path.join(args.out, 'submission.csv.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr('submission.csv', pd.DataFrame({'id': ids, 'curves': rows}).to_csv(index=False))
    ncur = [len(json.loads(r)) for r in rows]
    print(f'wrote {zp} ({os.path.getsize(zp) / 1e6:.0f} MB) wells={len(ids)} empty={sum(c == 0 for c in ncur)} curves/well mean={np.mean(ncur):.1f} max={max(ncur)}', flush=True)


if __name__ == '__main__':
    main()

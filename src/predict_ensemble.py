"""複数モデル（+ 左右反転 TTA）の曲線単位アンサンブルでテストを推論し、submission.csv.zip を作る。坑井ごとに保存して再開可能。
usage: python3 src/predict_ensemble.py --out subs/ens1 --members runs/v1cfg_100k/best.pt runs/cnxt_100k/best.pt runs/v1cfg_100k/best.pt:flip --t 0.45 --mode select"""
import os, sys, json, time, argparse, zipfile, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from data import ROOT
from model import CurveNet
from evaluate import raw_outputs
from ensemble import window_candidates, fuse, to_polylines
from infer import pack, to_json
from predict_test import find_tif, validate_row
from tiffwin import TiffRows
from thin import thin, thin_rdp


def load(ckpt, dev):
    cfg = json.load(open(os.path.join(os.path.dirname(ckpt), 'args.json')))
    m = CurveNet(cfg['enc'], None, n_queries=cfg['queries'], stride=cfg.get('stride', 2), fine=cfg.get('fine', 0), refine=cfg.get('refine', 0), proto=cfg.get('proto', 0), proto_it=cfg.get('proto_it', 1), proto_beta=cfg.get('proto_beta', 0.0), proto_ext=cfg.get('proto_ext', 0), proto_style=cfg.get('proto_style', 0), proto_mask=cfg.get('proto_mask', 0)).to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)['model']); m.eval().fast()      # fast: 計算の並びを変えて速くする (結果は丸めの差だけ)
    return m, cfg


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--out', required=True); a.add_argument('--members', nargs='+', required=True)
    a.add_argument('--t', type=float, default=0.45); a.add_argument('--mode', default='select'); a.add_argument('--match', type=float, default=0.5)
    a.add_argument('--t_ex', type=float, default=0.7); a.add_argument('--batch', type=int, default=2)
    args = a.parse_args()
    os.makedirs(os.path.join(args.out, 'wells'), exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, 'args.json'), 'w'), indent=1)
    dev = torch.device('cuda')
    models = {}
    members = []
    for spec in args.members:
        ck, _, flag = spec.partition(':')
        if ck not in models: models[ck] = load(ck, dev)
        members.append((ck, flag == 'flip'))
    ids = pd.read_csv(os.path.join(ROOT, 'sample_submission.csv'), dtype=str).id.tolist()
    t0, fails = time.time(), []
    for n, i in enumerate(ids):
        f = os.path.join(args.out, 'wells', f'{i}.json')
        if os.path.exists(f): continue
        curves = []
        try:
            p = find_tif(i)
            H = TiffRows(p).H
            for attempt in range(3):
                try:
                    raws = []
                    for ck, flip in members:
                        m, cfg = models[ck]
                        raws.append(raw_outputs(m, p, dev, [(0, H)], batch=args.batch, max_w=cfg.get('max_w', 2048), hflip=flip))
                    break
                except Exception:
                    torch.cuda.empty_cache(); time.sleep(5)
                    if attempt == 2: raise
            pieces = []
            for ws in zip(*raws):
                pieces += to_polylines(fuse([window_candidates(w, args.t_ex) for w in ws], mode=args.mode, match=args.match), ws[0]['y0'], args.t)
            curves = thin_rdp(pack(pieces), 1.0)        # 形を変えない点だけを落とす（等間隔の間引きは検証で 0.010 下がる）
            validate_row(to_json(curves))
        except Exception as e:
            fails.append((i, repr(e)[:150])); curves = []
        with open(f + '.tmp', 'w') as fh: fh.write(to_json(curves))
        os.replace(f + '.tmp', f)
        if (n + 1) % 50 == 0: print(f'{n + 1}/{len(ids)} {time.time() - t0:.0f}s fails={len(fails)}', flush=True)
    rows = [open(os.path.join(args.out, 'wells', f'{i}.json')).read() for i in ids]
    for r in rows: validate_row(r)
    zp = os.path.join(args.out, 'submission.csv.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('submission.csv', pd.DataFrame({'id': ids, 'curves': rows}).to_csv(index=False))
    ncur = [len(json.loads(r)) for r in rows]
    print(f'wrote {zp} ({os.path.getsize(zp) / 1e6:.0f} MB) wells={len(ids)} empty={sum(c == 0 for c in ncur)} '
          f'curves/well mean={np.mean(ncur):.1f} max={max(ncur)} fails={len(fails)} {fails[:5]}', flush=True)


if __name__ == '__main__':
    main()

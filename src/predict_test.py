"""テスト 1,000 坑井を推論して submission.csv.zip を作る。坑井ごとに結果を保存するので中断しても再開できる。
usage: python3 src/predict_test.py --ckpt runs/x/best.pt --out subs/x"""
import os, sys, json, time, argparse, zipfile, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from data import ROOT
from model import CurveNet
from infer import predict_well, to_json
from thin import thin
sys.path.insert(0, ROOT)
import metric  # noqa


def find_tif(i):
    for d in ('test_images_01', 'test_images_02'):
        p = os.path.join(ROOT, d, f'{i}.tif')
        if os.path.exists(p): return p
    return None


def validate_row(cell):
    """metric と同じ検査（300 本・500 万点・長さ制限など）を通す。"""
    metric._parse_curves(cell, metric.ParticipantVisibleError, 'well')


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--ckpt', required=True); a.add_argument('--out', required=True)
    a.add_argument('--enc', default='resnet34'); a.add_argument('--queries', type=int, default=40)
    a.add_argument('--t_cls', type=float, default=0.7); a.add_argument('--t_ex', type=float, default=0.7)
    a.add_argument('--min_rows', type=int, default=60); a.add_argument('--batch', type=int, default=4)
    a.add_argument('--max_w', type=int, default=0); a.add_argument('--thin', type=int, default=-1, help='-1: 点間隔が約 4 行になるよう自動、0: 間引かない')
    args = a.parse_args()
    os.makedirs(os.path.join(args.out, 'wells'), exist_ok=True)
    dev = torch.device('cuda')
    cfg = os.path.join(os.path.dirname(args.ckpt), 'args.json')
    cfg = json.load(open(cfg)) if os.path.exists(cfg) else {}
    stride = cfg.get('stride', 2); max_w = args.max_w or cfg.get('max_w', 2048)
    model = CurveNet(cfg.get('enc', args.enc), None, n_queries=cfg.get('queries', args.queries), stride=stride, fine=cfg.get('fine', 0), refine=cfg.get('refine', 0), proto=cfg.get('proto', 0)).to(dev)
    model.load_state_dict(torch.load(args.ckpt, map_location=dev, weights_only=False)['model']); model.eval()
    ids = pd.read_csv(os.path.join(ROOT, 'sample_submission.csv'), dtype=str).id.tolist()
    t0 = time.time(); fails = []
    for n, i in enumerate(ids):
        f = os.path.join(args.out, 'wells', f'{i}.json')
        if os.path.exists(f): continue
        p = find_tif(i); curves = []
        try:
            if p is None: raise FileNotFoundError(i)
            for attempt in range(3):                                 # GPU の一時的なエラーに備えて再試行
                try:
                    curves = predict_well(model, p, dev, batch=args.batch, max_w=max_w, t_cls=args.t_cls, t_ex=args.t_ex, min_rows=args.min_rows)
                    break
                except Exception:
                    torch.cuda.empty_cache(); time.sleep(5)
                    if attempt == 2: raise
            k = args.thin if args.thin >= 0 else max(1, 4 // stride)
            if k > 1: curves = thin(curves, k)
            validate_row(to_json(curves))
        except Exception as e:
            raise RuntimeError(f"Prediction failed for {i}") from e
        with open(f + '.tmp', 'w') as fh: fh.write(to_json(curves))
        os.replace(f + '.tmp', f)
        if (n + 1) % 50 == 0:
            el = time.time() - t0; print(f'{n + 1}/{len(ids)} {el:.0f}s fails={len(fails)}', flush=True)
    rows = []
    for i in ids:
        cell = open(os.path.join(args.out, 'wells', f'{i}.json')).read()
        validate_row(cell); rows.append(cell)
    sub = pd.DataFrame({'id': ids, 'curves': rows})
    assert sub.id.is_unique and len(sub) == len(ids)
    zp = os.path.join(args.out, 'submission.csv.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('submission.csv', sub.to_csv(index=False))
    ncur = [len(json.loads(c)) for c in rows]
    print(f'wrote {zp} ({os.path.getsize(zp) / 1e6:.0f} MB) wells={len(ids)} empty={sum(c == 0 for c in ncur)} '
          f'curves/well mean={np.mean(ncur):.1f} max={max(ncur)} fails={len(fails)} {fails[:5]}', flush=True)


if __name__ == '__main__':
    main()

"""検証坑井でモデル出力を一度だけ計算して保存し、後処理の閾値を CPU で掃引する。
usage: python3 src/evaluate.py --ckpt runs/x/best.pt --part b12 --n 40 [--ids_from runs/x/val_pred.csv]"""
import os, sys, json, argparse, pickle, itertools, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from data import well_list, load_target, ROOT
from model import CurveNet
from infer import WIN, pack
from tiffwin import TiffRows
sys.path.insert(0, ROOT)
import metric  # noqa


@torch.no_grad()
def second_peak(P, am, stride, r=4):
    """行ごとの x 分布の 2 番目の山 (1 番目の山から r 区間より離れた所)。戻り値: (位置 px, その高さ)"""
    if not len(P): z = P.new_zeros(P.shape[:2]); return z, z
    w = P.shape[-1]; i = (am[..., None] + torch.arange(-r, r + 1, device=P.device)).clamp(0, w - 1); Q = P.clone().scatter_(-1, i, 0.0); p2, j = Q.max(-1); return j.float() * stride + (stride - 1) / 2, p2


BOX = int(os.environ.get('BOX', 0))
VT = False                    # True: 行ごとの最大ではなく、縦のつながりを考えて線の位置を決める (飛びだけを軽く減点。b12 の単体で +0.003)
_vt = {}


def best_path(P, ex):
    """P (K,h,w) 確率、ex (K,h) 存在の logit -> 行ごとの位置 (K,h)"""
    if BOX and len(P): P = torch.nn.functional.avg_pool1d(P, 2 * BOX + 1, 1, BOX, count_include_pad=False)       # 採点は 4px 以内なら当たりなので、±BOX 区間 (1 区間 2px) の確率の合計が最大の位置を選ぶ
    if not VT or not len(P): return P.argmax(-1)
    import ctypes
    from multiprocessing.pool import ThreadPool
    if not _vt:
        _vt['lib'] = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'c', 'vit.so')); _vt['pool'] = ThreadPool(6)
    lp = P.clamp(min=7e-7).log().clamp(min=-14.2).cpu().numpy().astype(np.float32); e = torch.sigmoid(ex.float()).cpu().numpy().astype(np.float32); K, h, w = lp.shape; out = np.zeros((K, h), np.int32); pen = np.zeros(31, np.float32); C = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))
    _vt['pool'].map(lambda k: _vt['lib'].vit(C(lp[k], ctypes.c_float), C(e[k], ctypes.c_float), h, w, C(pen, ctypes.c_float), ctypes.c_float(1.0), 30, C(out[k], ctypes.c_int)), range(K))
    return torch.from_numpy(out.astype(np.int64)).to(P.device)


@torch.no_grad()
def raw_outputs_tiled(model, path, device, row_ranges, stride, hflip=False, tile=1536, step=1024):
    """幅の広い画像を縮小せず、幅 tile の横タイルに分けて推論する。各候補は、平均 x がいちばん中央に近いタイルのものだけを残す。"""
    rd = TiffRows(path); H, W = rd.H, rd.W
    x0s = sorted(set(min(a, W - tile) for a in range(0, W - tile + step, step)))
    bnd = [0.0] + [(x0s[k] + tile + x0s[k + 1]) / 2 for k in range(len(x0s) - 1)] + [float(W)]
    res = []
    for y0 in [y for y in range(0, H, WIN) if any(y < b and y + WIN > a for a, b in row_ranges)]:
        im = rd.read(y0, y0 + WIN); parts = {'cls': [], 'ex': [], 'x': [], 'pk': [], 'x2': [], 'p2': []}
        for k, x0 in enumerate(x0s):
            t = im[:, x0:x0 + tile]
            if hflip: t = np.ascontiguousarray(t[:, ::-1])
            x = torch.from_numpy(np.ascontiguousarray(t)).permute(2, 0, 1)[None].to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(x)
            pc = torch.sigmoid(out['cls'][0].float()); keep = (pc > 0.05).nonzero().squeeze(1)
            P = torch.softmax(out['lx'][0, keep].float(), -1); am = best_path(P, out['ex'][0, keep]); w = P.shape[-1]
            idx = (am[..., None] + torch.arange(-2, 3, device=P.device)).clamp(0, w - 1)
            pw = P.gather(-1, idx); xb = (pw * idx.float()).sum(-1) / pw.sum(-1).clamp(min=1e-6)
            xs = (xb * stride + (stride - 1) / 2).cpu().numpy().astype(np.float32)
            xs = ((tile - 1 - xs) if hflip else xs) + x0
            ex = torch.sigmoid(out['ex'][0, keep].float()).cpu().numpy(); cl = pc[keep].cpu().numpy(); pk = (P.gather(-1, am[..., None]).squeeze(-1) if VT else P.max(-1).values).cpu().numpy(); x2, p2 = (t.cpu().numpy() for t in second_peak(P, am, stride)); x2 = ((tile - 1 - x2) if hflip else x2) + x0
            for q in range(len(cl)):
                on = ex[q] > 0.5
                if on.sum() < 5: continue
                mx = float(xs[q][on].mean())
                if bnd[k] <= mx < bnd[k + 1]:
                    parts['cls'].append(cl[q]); parts['ex'].append(ex[q]); parts['x'].append(xs[q]); parts['pk'].append(pk[q]); parts['x2'].append(x2[q]); parts['p2'].append(p2[q])
        n = im.shape[0] // stride
        res.append({'y0': y0, 'scale': 1, 'stride': stride, 'cls': np.array(parts['cls'], np.float32),
                    'ex': np.array(parts['ex'], np.float16).reshape(len(parts['cls']), -1) if parts['cls'] else np.zeros((0, n), np.float16),
                    'x': np.array(parts['x'], np.float32).reshape(len(parts['cls']), -1) if parts['cls'] else np.zeros((0, n), np.float32),
                    **{k: np.array(parts[k], np.float32).reshape(len(parts['cls']), -1) if parts['cls'] else np.zeros((0, n), np.float32) for k in ('pk', 'x2', 'p2')}})
    rd.close()
    return res


@torch.no_grad()
def raw_outputs(model, path, device, row_ranges, stride=None, batch=2, max_w=2048, hflip=False, tile=0, pad_to=0, vflip=False):
    stride = stride or model.stride
    if tile:
        _rd = TiffRows(path); _W = _rd.W; _rd.close()
        if _W > max_w: return raw_outputs_tiled(model, path, device, row_ranges, stride, hflip=hflip, tile=tile)
    """窓ごとに、クエリの cls 確率・行ごとの存在確率・行ごとの x（元画像座標）を保存する。"""
    rd = TiffRows(path); H, W = rd.H, rd.W
    scale = 2 if W > max_w else 1
    wins = [y for y in range(0, H, WIN) if any(y < b and y + WIN > a for a, b in row_ranges)]
    res = []
    import cv2
    for i in range(0, len(wins), batch):
        ys = wins[i:i + batch]; imgs = []
        for y0 in ys:
            im = rd.read(y0, y0 + WIN)
            if scale > 1: im = cv2.resize(im, (W // scale, WIN // scale), interpolation=cv2.INTER_AREA)
            if hflip: im = np.ascontiguousarray(im[:, ::-1])
            if vflip:                                                      # 出力の行 r は画像の行 2r に対応するので、1 行ずらして反転し偶数行どうしを対応させる
                im = np.concatenate([np.full_like(im[:1], 255), im[::-1][:-1]])
            imgs.append(im)
        hh, ww = imgs[0].shape[:2]; Wp = (ww + 31) // 32 * 32; Hp = (hh + 31) // 32 * 32
        Wp = max(Wp, pad_to)                                              # 学習時と同じく、狭い画像は右側を白で埋める
        x = np.full((len(imgs), Hp, Wp, 3), 255, np.uint8)
        for j, im in enumerate(imgs): x[j, :hh, :ww] = im
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x)
        for j, y0 in enumerate(ys):
            pc = torch.sigmoid(out['cls'][j].float())
            keep = (pc > 0.05).nonzero().squeeze(1)
            P = torch.softmax(out['lx'][j, keep].float(), -1)
            am = best_path(P, out['ex'][j, keep]); w = P.shape[-1]
            idx = (am[..., None] + torch.arange(-2, 3, device=P.device)).clamp(0, w - 1)
            pw = P.gather(-1, idx); xb = (pw * idx.float()).sum(-1) / pw.sum(-1).clamp(min=1e-6)
            pk = P.gather(-1, am[..., None]).squeeze(-1) if VT else P.max(-1).values      # 行ごとの x 分布のピーク値（確信度）
            x2, p2 = second_peak(P, am, stride)
            if vflip:                                                      # 上下反転して推論した結果を、元の行の並びに戻す
                nr = imgs[j].shape[0] // stride
                fl = lambda t: torch.cat([t[:, :1], t[:, 1:nr].flip(1), t[:, nr:]], 1)
                xb, pk, x2, p2 = fl(xb), fl(pk), fl(x2), fl(p2); e = fl(out['ex'][j, keep]); e[:, 0] = -20.0; out['ex'][j, keep] = e
            res.append({'y0': y0, 'scale': scale, 'stride': stride, 'cls': pc[keep].cpu().numpy(),
                        'ex': torch.sigmoid(out['ex'][j, keep].float()).cpu().numpy().astype(np.float16),
                        'x': (lambda v: (W - 1 - v) if hflip else v)(((xb * stride + (stride - 1) / 2) * scale).cpu().numpy().astype(np.float32)),
                        'x2': (lambda v: (W - 1 - v) if hflip else v)((x2 * scale).cpu().numpy().astype(np.float32)), 'p2': p2.cpu().numpy().astype(np.float32),
                        'pk': pk.cpu().numpy().astype(np.float32)})
    rd.close()
    return res


def decode(raw, t_cls=0.5, t_ex=0.5, min_rows=60, gap_rows=8, stride=2, dedup=0.0, xkey='x'):
    pieces = []
    for r in raw:
        s = r.get('stride', stride) * r['scale']
        cand = []
        for k in np.flatnonzero(r['cls'] > t_cls):
            rows = np.flatnonzero(r['ex'][k] > t_ex)
            if len(rows) * s < min_rows: continue
            cand.append((r['cls'][k], k, rows))
        # 重複除去（オプション）: 既に採用した曲線と大半の行で 2px 以内なら捨てる
        chosen = []
        for c, k, rows in sorted(cand, key=lambda t: -t[0]):
            if dedup > 0:
                dup = False
                for _, k2, rows2 in chosen:
                    com = np.intersect1d(rows, rows2)
                    if len(com) > dedup * len(rows) and np.mean(np.abs(r[xkey][k, com] - r[xkey][k2, com]) <= 2) > 0.9:
                        dup = True; break
                if dup: continue
            chosen.append((c, k, rows))
        for c, k, rows in chosen:
            ys = rows * s + r['y0']; xs = r[xkey][k, rows]
            cur, prev = [], None
            for y, x in zip(ys, xs):
                if prev is not None and y - prev > gap_rows: cur.append(None)
                cur.append([int(round(float(x))), int(y)]); prev = y
            pieces.append(cur)
    return pack(pieces)


def score(sol, preds, details=False):
    sub = pd.DataFrame({'id': sol.id, 'curves': [json.dumps(preds[i], separators=(',', ':')) for i in sol.id]})
    pw = metric.score_per_well(sol[['id', 'curves', 'zone', 'Usage']], sub, 'id')
    v = np.array([x for x in pw.values() if x is not None])
    out = {'score': v.mean()}
    if details:
        PC = lambda c: metric._parse_curves(c, ValueError, 'x')
        d = [metric.score_well(PC(sol.curves[k]), PC(sub.curves[k]), metric._parse_zone(sol.zone[k]), details=True, chunk=WIN)
             for k in range(len(sol))]
        d = np.array([x for x in d if x is not None])
        out.update(pairs=d[:, 1].mean(), missed=d[:, 2].mean(), spurious=d[:, 3].mean())
    return out, pw


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--ckpt', required=True); a.add_argument('--part', default='b12'); a.add_argument('--n', type=int, default=40)
    a.add_argument('--ids_from', default=''); a.add_argument('--max_w', type=int, default=0); a.add_argument('--hflip', action='store_true'); a.add_argument('--vflip', action='store_true'); a.add_argument('--enc', default='resnet34'); a.add_argument('--queries', type=int, default=40)
    args = a.parse_args()
    cache = args.ckpt + f'.raw_{args.part}_{args.n}' + (f'_mw{args.max_w}' if args.max_w else '') + ('_ids' if args.ids_from else '') + ('_hflip' if args.hflip else '') + ('_vflip' if args.vflip else '') + '.pkl'
    wells = well_list([args.part])
    if args.ids_from:
        ids = set(pd.read_csv(args.ids_from, dtype=str).id); wells = [w for w in wells if w[0] in ids]
    else:
        rng = np.random.default_rng(0); wells = [wells[i] for i in sorted(rng.choice(len(wells), min(args.n, len(wells)), replace=False))]
    if os.path.exists(cache):
        raws = pickle.load(open(cache, 'rb'))
    else:
        dev = torch.device('cuda')
        cfg = os.path.join(os.path.dirname(args.ckpt), 'args.json')
        cfg = json.load(open(cfg)) if os.path.exists(cfg) else {}
        model = CurveNet(cfg.get('enc', args.enc), None, n_queries=cfg.get('queries', args.queries), stride=cfg.get('stride', 2), fine=cfg.get('fine', 0), refine=cfg.get('refine', 0), proto=cfg.get('proto', 0)).to(dev)
        model.load_state_dict(torch.load(args.ckpt, map_location=dev, weights_only=False)['model']); model.eval()
        raws = {}
        for wid, part, ip, tp in wells:
            _, zone = load_target(tp)
            raws[wid] = raw_outputs(model, ip, dev, [(float(z[1]), float(z[3])) for z in zone], max_w=args.max_w or cfg.get('max_w', 2048), hflip=args.hflip, vflip=args.vflip)
        pickle.dump(raws, open(cache, 'wb'))
    sol = pd.read_csv(os.path.join(ROOT, f'train_curves_{args.part}.csv'), dtype={'id': str}, usecols=['id', 'curves', 'zone'])
    sol = sol[sol.id.isin(raws)].reset_index(drop=True); sol['Usage'] = 'Public'
    base, pw = score(sol, {i: decode(raws[i]) for i in sol.id}, details=True)
    print('default', {k: round(float(v), 4) for k, v in base.items()}, flush=True)
    pd.Series(pw).to_csv(args.ckpt + '.perwell.csv')
    best = (base['score'], {})
    for t_cls, t_ex, min_rows in itertools.product([0.3, 0.5, 0.7, 0.85], [0.3, 0.5, 0.7], [60, 200, 400]):
        kw = dict(t_cls=t_cls, t_ex=t_ex, min_rows=min_rows)
        s, _ = score(sol, {i: decode(raws[i], **kw) for i in sol.id})
        if s['score'] > best[0]: best = (s['score'], kw)
    print('best', round(best[0], 4), best[1], flush=True)
    for gap in (8, 30, 100):
        for dd in (0.0, 0.5):
            kw = dict(best[1], gap_rows=gap, dedup=dd)
            s, _ = score(sol, {i: decode(raws[i], **kw) for i in sol.id}, details=True)
            print('gap', gap, 'dedup', dd, {k: round(float(v), 4) for k, v in s.items()}, flush=True)


if __name__ == '__main__':
    main()

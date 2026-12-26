"""推論: 1,600 行の整列窓ごとにモデルを回し、クエリごとの x(y) を折れ線にして坑井単位にまとめる。"""
import json, numpy as np, torch, cv2
from tiffwin import TiffRows

WIN = 1600


def decode_window(lx, ex, cls, y0, scale=1, stride=2, t_cls=0.5, t_ex=0.5, min_rows=60, gap_rows=8):
    """1 窓分の出力 (N,h,w),(N,h),(N,) -> 折れ線のリスト（元画像座標）。"""
    out = []
    p_cls = torch.sigmoid(cls)
    keep = (p_cls > t_cls).nonzero().squeeze(1)
    if len(keep) == 0:
        return out
    P = torch.softmax(lx[keep].float(), -1)                      # (k,h,w)
    E = torch.sigmoid(ex[keep].float()) > t_ex                   # (k,h)
    am = P.argmax(-1)                                            # (k,h)
    w = P.shape[-1]
    offs = torch.arange(-2, 3, device=P.device)
    idx = (am[..., None] + offs).clamp(0, w - 1)
    pw = P.gather(-1, idx)
    xb = (pw * idx.float()).sum(-1) / pw.sum(-1).clamp(min=1e-6)  # 局所 soft-argmax
    xb, E = xb.cpu().numpy(), E.cpu().numpy()
    for k in range(len(keep)):
        rows = np.flatnonzero(E[k])
        if len(rows) * stride * scale < min_rows:
            continue
        xs = (xb[k, rows] * stride + (stride - 1) / 2) * scale
        ys = rows * stride * scale + y0
        c, prev = [], None
        for y, x in zip(ys, xs):
            if prev is not None and y - prev > gap_rows:
                c.append(None)
            c.append([int(round(x)), int(y)])
            prev = y
        out.append(c)
    return out


def clean(c):
    """1 点だけの部分を除去し、None の連続を整理する。"""
    parts, cur = [], []
    for p in c:
        if p is None:
            if len(cur) >= 2: parts.append(cur)
            cur = []
        else:
            cur.append(p)
    if len(cur) >= 2: parts.append(cur)
    res = []
    for q in parts:
        res += ([None] if res else []) + q
    return res


def pack(pieces, max_curves=300):
    """別々の窓にある断片は同じ曲線 ID に詰めても採点は変わらない -> 300 本制限を回避。"""
    pieces = [c for c in (clean(c) for c in pieces) if c]
    bins, occ = [], []
    for c in sorted(pieces, key=lambda c: -len(c)):
        ys = [p[1] for p in c if p]
        wset = set(range(min(ys) // WIN, max(ys) // WIN + 1))
        for b, o in zip(bins, occ):
            if not (o & wset):
                b.extend([None] + c); o |= wset; break
        else:
            bins.append(list(c)); occ.append(set(wset))
    return bins[:max_curves]


@torch.no_grad()
def predict_well(model, path, device, row_ranges=None, batch=2, stride=None, max_w=2048, amp=True, pad_to=0, **kw):
    stride = stride or model.stride
    """row_ranges: [(ya,yb),...] を含む窓だけ推論する（検証時は zone の行範囲、テスト時は None = 全行）。"""
    rd = TiffRows(path)
    H, W = rd.H, rd.W
    scale = 2 if W > max_w else 1
    wins = list(range(0, H, WIN))
    if row_ranges is not None:
        wins = [y for y in wins if any(y < b and y + WIN > a for a, b in row_ranges)]
    pieces = []
    for i in range(0, len(wins), batch):
        ys = wins[i:i + batch]
        imgs = []
        for y0 in ys:
            im = rd.read(y0, y0 + WIN)
            if scale > 1:
                im = cv2.resize(im, (W // scale, WIN // scale), interpolation=cv2.INTER_AREA)
            imgs.append(im)
        hh, ww = imgs[0].shape[:2]
        Wp = max((ww + 31) // 32 * 32, pad_to)
        Hp = (hh + 31) // 32 * 32
        x = np.full((len(imgs), Hp, Wp, 3), 255, np.uint8)
        for j, im in enumerate(imgs):
            x[j, :hh, :ww] = im
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp and device.type == 'cuda'):
            out = model(x)
        for j, y0 in enumerate(ys):
            segs = decode_window(out['lx'][j], out['ex'][j], out['cls'][j], y0, scale=scale, stride=stride, **kw)
            pieces += segs
    rd.close()
    return pack(pieces)


def to_json(curves):
    return json.dumps(curves, separators=(',', ':'))

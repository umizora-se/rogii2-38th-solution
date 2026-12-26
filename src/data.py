"""学習用データセット: 坑井画像からランダムな窓 (H 行 x Wc 列) を切り出し、曲線ごとの行方向 x を教師として返す。"""
import os, random, cv2, numpy as np, pandas as pd, torch
from functools import lru_cache
from tiffwin import TiffRows

ROOT = os.path.join(os.path.dirname(__file__), '..', 'data')


def image_path(part, wid, root=ROOT):
    for d in (f'train_images_{part}', f'sample/train_images_{part}'):
        p = os.path.join(root, d, f'{wid}.tif')
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    return None


def well_list(parts, root=ROOT):
    man = pd.read_csv(os.path.join(root, 'train_manifest.csv'), dtype=str)
    man = man[man.part.isin(parts)]
    rows = []
    for r in man.itertuples():
        p = image_path(r.part, r.id, root)
        t = os.path.join(root, 'targets', f'{r.id}.npz')
        if p and os.path.exists(t):
            rows.append((r.id, r.part, p, t))
    return rows


@lru_cache(maxsize=256)
def load_target(path):
    t = np.load(path)
    y0, n, x = t['y0'], t['n'], t['x']
    offs = np.concatenate([[0], np.cumsum(n)])
    curves = [(int(y0[k]), x[offs[k]:offs[k + 1]]) for k in range(len(y0))]
    return curves, t['zone']


def crowd_score(tx):
    """窓内の曲線が、他の曲線から 8px 以内にある行の割合（0〜1）。"""
    if len(tx) < 2:
        return 0.0
    d = np.abs(tx[:, None, :] - tx[None, :, :])
    d[np.arange(len(tx)), np.arange(len(tx))] = np.inf
    near = np.nanmin(np.where(np.isnan(d), np.inf, d), axis=1) <= 8
    valid = ~np.isnan(tx)
    return float(near[valid].mean()) if valid.any() else 0.0


class _ReaderCache:
    """ワーカーごとに直近の TIFF リーダーを保持（CCITT 画像は全体展開が必要なため）。"""
    def __init__(self, n=4):
        self.n, self.d = n, {}

    def get(self, path):
        if path in self.d:
            self.d[path] = self.d.pop(path)
            return self.d[path]
        r = TiffRows(path)
        self.d[path] = r
        while len(self.d) > self.n:
            k = next(iter(self.d)); self.d.pop(k).close()
        return r


class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, wells, H=1600, Wc=1024, n_max=40, length=100000, min_rows=50, aug=True, seed=0, crowd=0.0, narrow=0.0, hard=0.0, light=False, binar=0.0, faint=0.0, edge=0.0):
        self.edge = edge                        # >0: この確率で、採点範囲の四角の上端か下端 (坑井の最初・最後・継ぎ目) を、窓の中のどこにでも置く。普段の窓は端から 400 行以内にしか来ないが、推論は 1,600 行ごとの固定位置なので、端は窓の中ほどにも来る
        self.faint = faint                      # >0: 2 値の画像 (白黒化したものを含む) の線を、この確率でかすれさせる (テストの白黒には、細い点線のようにかすれたスキャンがある)
        self.binar = binar                      # >0: カラー画像を、この確率で白黒 2 値にする (テストの 2 割は 1 ビットの白黒画像で、学習には 327 坑井しか無い)
        self.light = light                      # True: 弱い画像加工。テストは学習と同じ様式・同じ色なので、色の入れ替えや強い反転で本来の見え方を減らさない
        self.narrow = narrow                    # >0: 幅 1200px 以下の坑井を、この確率で横に 1.2〜1.8 倍に拡大する (推論時の拡大に合わせる)
        self.crowd = crowd                      # >0: 曲線が密集した窓を多めに採る（孤立した窓は確率 1-crowd で捨てる）
        self.wells, self.H, self.Wc, self.n_max = wells, H, Wc, n_max
        self.length, self.min_rows, self.aug = length, min_rows, aug
        self.hard = hard; self.hw = {}                         # hard > 0: この確率で、今のモデルの失点が大きい坑井・窓 (runs/train_window_S.pkl) を優先して選ぶ
        if hard > 0:
            d = pd.read_pickle(os.path.join(ROOT, '..', 'runs/train_window_S.pkl')); ws = d.groupby('id').S.mean(); bad = set(ws.index[ws < 0.3]); n0 = len(self.wells); self.wells = [w for w in self.wells if w[0] not in bad]   # 0.3 未満は注釈が画像とずれている疑い
            self.hw = {i: (g.wi.values, (1.05 - g.S.values) / (1.05 - g.S.values).sum()) for i, g in d.groupby('id')}; p = np.array([np.clip(1 - ws.get(w[0], .85), .03, .4) for w in self.wells]); self.wp = np.cumsum(p / p.sum()); print('hard sampling: 外した坑井', n0 - len(self.wells), '失点で重み付けした坑井', len(self.hw), flush=True)
        self.readers = None
        self.seed = seed

    def __len__(self):
        return self.length

    def sample_window(self, rng, curves, zone, W, Wc):
        H = self.H
        r = zone[rng.integers(len(zone))]
        zy0, zy1 = r[1], r[3]
        lo, hi = zy0 - H * 0.25, max(zy0 - H * 0.25, zy1 - H * 0.75)
        y0 = int(rng.uniform(lo, hi))
        cx = (r[0] + r[2]) / 2
        if W <= Wc:
            x0 = 0
        else:
            x0 = int(np.clip(cx - rng.uniform(0.2, 0.8) * Wc, 0, W - Wc))
        return y0, x0

    def build_targets(self, curves, zone, y0, x0, W, Wc):
        H = self.H
        rows = np.arange(y0, y0 + H)
        tx = np.full((self.n_max, H), np.nan, np.float32)      # 曲線ごとの x (クロップ座標)
        neg = np.zeros((self.n_max, H), bool)                   # 「この行には曲線が無い」と言える行
        g = 0
        # zone の行範囲（矩形ごと）
        for (cy0, X) in curves:
            a, b = max(y0, cy0), min(y0 + H, cy0 + len(X))
            if b - a < self.min_rows:
                continue
            xs = X[a - cy0:b - cy0].astype(np.float32)
            valid = xs >= 0
            xc = xs / 4.0 - x0
            valid &= (xc >= 0) & (xc <= Wc - 1)
            if valid.sum() < self.min_rows:
                continue
            if g >= self.n_max:
                break
            tx[g, a - y0:b - y0] = np.where(valid, xc, np.nan)
            # 曲線の存在範囲外で、かつ曲線が属する zone 矩形の行範囲内を負例にする
            medx = np.median(xs[xs >= 0]) / 4.0
            for zr in zone:
                if zr[0] - 5 <= medx <= zr[2] + 5:
                    za, zb = int(max(zr[1], y0)), int(min(zr[3], y0 + H))
                    if zb > za:
                        m = np.zeros(H, bool); m[za - y0:zb - y0] = True
                        m[max(0, cy0 - y0):max(0, min(H, cy0 + len(X) - y0))] = False
                        neg[g] |= m
            g += 1
        zmask = np.zeros((H, Wc), bool)
        for zr in zone:
            ya, yb = int(max(zr[1], y0)) - y0, int(min(zr[3], y0 + H)) - y0
            xa, xb = int(max(zr[0], x0)) - x0, int(min(zr[2], x0 + Wc)) - x0
            if yb > ya and xb > xa:
                zmask[ya:yb, xa:xb] = True
        return tx, neg, zmask, g

    def augment(self, rng, img, tx, neg, zmask, Wc):
        H = self.H; P = (.3, .1, .05, .05, .3, .1) if self.light else (.5, .3, .3, .15, .5, .2); c, d = (.1, 10) if self.light else (.25, 25)
        if rng.random() < P[0]:                                 # 左右反転
            img = img[:, ::-1]; zmask = zmask[:, ::-1]; tx = (Wc - 1) - tx
        if rng.random() < P[1]:                                 # 上下反転（曲線は y の関数のまま）
            img = img[::-1]; zmask = zmask[::-1]; tx = tx[:, ::-1]; neg = neg[:, ::-1]
        if self.binar > 0 and rng.random() < self.binar and len(np.unique(img[::8, ::8])) > 2:      # 白黒 2 値化 (すでに 2 値の画像はそのまま)
            f = img.astype(np.float32); ink = (f @ np.array([.299, .587, .114], np.float32)) < rng.uniform(150, 235)
            if rng.random() < .8: ink |= (f.max(2) - f.min(2)) > rng.uniform(60, 120)                 # 明るい色の線 (黄・水色) も黒い線として残す
            if rng.random() < .25: ink = cv2.dilate(ink.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0  # 線を太らせる
            if rng.random() < .3: ink ^= rng.random(ink.shape) < rng.uniform(.0003, .002)             # スキャンの粒
            if ink.mean() < .3: img = np.repeat(np.where(ink, 0, 255).astype(np.uint8)[:, :, None], 3, 2)   # 塗りつぶしで真っ黒になる窓は元のまま
        if self.faint > 0 and rng.random() < self.faint and len(np.unique(img[::8, ::8])) <= 2:   # かすれたスキャン: 黒い画素を間引く / 細らせる
            ink = img[:, :, 0] < 128
            if rng.random() < .4: ink = cv2.erode(ink.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
            ink &= rng.random(ink.shape) > rng.uniform(.1, .55)
            img = np.repeat(np.where(ink, 0, 255).astype(np.uint8)[:, :, None], 3, 2)
        img = img.astype(np.float32)
        if rng.random() < P[2]:                                 # チャンネル入れ替え（色相の置換）
            img = img[:, :, rng.permutation(3)]
        if rng.random() < P[3]:                                 # グレースケール化
            img = np.repeat(img.mean(2, keepdims=True), 3, 2)
        if rng.random() < P[4]:                                 # 明るさ・コントラスト
            img = (img - 128) * rng.uniform(1 - c, 1 + c) + 128 + rng.uniform(-d, d)
        if rng.random() < P[5]:
            img = img + rng.normal(0, rng.uniform(2, 8), img.shape)
        return np.clip(img, 0, 255).astype(np.uint8), np.ascontiguousarray(tx), np.ascontiguousarray(neg), np.ascontiguousarray(zmask)

    def __getitem__(self, i):
        if self.readers is None:
            self.readers = _ReaderCache()
        rng = np.random.default_rng((self.seed, i, random.getrandbits(32)))
        for _ in range(10):
            hd = self.hard > 0 and rng.random() < self.hard; wid, part, ipath, tpath = self.wells[min(len(self.wells) - 1, int(np.searchsorted(self.wp, rng.random()))) if hd else rng.integers(len(self.wells))]
            curves, zone = load_target(tpath)
            rd = self.readers.get(ipath); W, sx = rd.W, 1.0
            if self.narrow > 0 and rd.W <= 1200 and rng.random() < self.narrow:
                sx = float(rng.uniform(1.2, 1.8)); W = int(round(rd.W * sx)); sx = W / rd.W
                curves = [(c0, np.where(X >= 0, np.round((X.astype(np.float32) / 4 + 0.5) * sx * 4 - 2), -1.0).astype(np.float32)) for c0, X in curves]
                zone = np.array(zone, dtype=np.float64); zone[:, 0] *= sx; zone[:, 2] *= sx
            # Wc=0: 切り出さず全幅を使う（32 の倍数まで白で埋める）
            Wc = self.Wc if self.Wc else (W + 31) // 32 * 32
            y0, x0 = self.sample_window(rng, curves, zone, W, Wc)
            if self.edge > 0 and part != 'test' and rng.random() < self.edge:
                r = zone[rng.integers(len(zone))]; y0 = max(0, int((r[1] if rng.random() < .5 else r[3] - 1) - rng.uniform(0, self.H)))
                if W > Wc: x0 = int(np.clip((r[0] + r[2]) / 2 - rng.uniform(0.2, 0.8) * Wc, 0, W - Wc))
            if hd and wid in self.hw: q, p = self.hw[wid]; y0 = int(rng.choice(q, p=p)) * 1600 + int(rng.integers(-500, 501))
            if part == 'test':                      # 擬似ラベルは 1600 行の窓ごとの予測で、境目をまたぐと別の線につながることがある。窓の位置を予測のときとそろえる
                z = zone[rng.integers(len(zone))]; n = max(1, int(np.ceil((z[3] - z[1]) / 1600))); y0 = int(z[1]) // 1600 * 1600 + 1600 * int(rng.integers(n))
            tx, neg, zmask, g = self.build_targets(curves, zone, y0, x0, W, Wc)
            if g > 0 and (self.crowd <= 0 or rng.random() < 1 - self.crowd + self.crowd * crowd_score(tx[:g])):
                break
        img = rd.read(y0, y0 + self.H)
        if sx != 1.0: img = cv2.resize(img, (W, self.H), interpolation=cv2.INTER_LINEAR)
        img = img[:, x0:x0 + Wc]
        if img.shape[1] < Wc:
            img = np.pad(img, ((0, 0), (0, Wc - img.shape[1]), (0, 0)), constant_values=255)
        if self.aug:
            img, tx, neg, zmask = self.augment(rng, img, tx, neg, zmask, Wc)
        return {
            'img': torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1),
            'tx': torch.from_numpy(tx),
            'neg': torch.from_numpy(neg),
            'zmask': torch.from_numpy(zmask),
            'ng': g,
        }

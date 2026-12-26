"""TIFF の一部の行だけを、ストリップ単位でデコードして読む（画像全体を展開しない）。"""
import numpy as np, tifffile

class TiffRows:
    def __init__(self, path):
        self.tf = tifffile.TiffFile(path)
        self.page = self.tf.pages[0]
        p = self.page
        self.H, self.W = p.shape[0], p.shape[1]
        self.rps = p.rowsperstrip if p.rowsperstrip and p.rowsperstrip < self.H else self.H
        self.offsets, self.counts = p.dataoffsets, p.databytecounts
        self.tiled = p.is_tiled
        self.photometric = p.photometric.name
        self.cmap = p.colormap if self.photometric == 'PALETTE' else None
        self.bits = None
        if p.compression.name not in ('LZW', 'NONE', 'ADOBE_DEFLATE', 'DEFLATE', 'PACKBITS'):
            # CCITT 等は tifffile で読めないので PIL で全体を読み、1bit に詰めて保持する
            from PIL import Image
            Image.MAX_IMAGE_PIXELS = None
            im = Image.open(path)
            if im.mode == '1':
                self.bits = np.packbits(np.array(im), axis=1)   # True = 白
            else:
                self.full = np.array(im.convert('RGB'))
                self.bits = 'rgb'

    def _to_rgb(self, a):
        if self.photometric == 'PALETTE':
            cm = self.cmap
            cm = (cm >> 8).astype(np.uint8) if cm.max() > 255 else cm.astype(np.uint8)
            return cm.T[a.reshape(a.shape[0], a.shape[1])]
        if a.dtype == bool or a.ndim == 2 or (a.ndim == 3 and a.shape[2] == 1):
            a = a.reshape(a.shape[0], a.shape[1])
            if a.dtype == bool or a.max() <= 1:
                a = (a.astype(np.uint8) * 255)
                if self.photometric == 'MINISWHITE': a = 255 - a
            elif self.photometric == 'MINISWHITE':
                a = 255 - a
            return np.repeat(a[:, :, None], 3, 2)
        if a.shape[2] >= 4:
            rgb = a[:, :, :3].astype(np.float32); al = a[:, :, 3:4].astype(np.float32) / 255
            return (rgb * al + 255 * (1 - al)).astype(np.uint8)   # 透明部分は白背景に合成
        return a[:, :, :3]

    def read(self, y0, y1):
        """行 [y0, y1) を RGB uint8 (y1-y0, W, 3) で返す。範囲外は白で埋める。"""
        out = np.full((y1 - y0, self.W, 3), 255, np.uint8)
        a, b = max(0, y0), min(self.H, y1)
        if b <= a: return out
        if self.bits is not None:
            if isinstance(self.bits, str):
                out[a - y0:b - y0] = self.full[a:b]
            else:
                w = np.unpackbits(self.bits[a:b], axis=1)[:, :self.W].astype(np.uint8) * 255
                out[a - y0:b - y0] = w[:, :, None]
            return out
        if self.tiled or self.rps >= self.H:
            arr = self.page.asarray()
            out[a - y0:b - y0] = self._to_rgb(arr[a:b]); return out
        s0, s1 = a // self.rps, (b - 1) // self.rps
        fh = self.tf.filehandle; parts = []
        for s in range(s0, s1 + 1):
            fh.seek(self.offsets[s]); data = fh.read(self.counts[s])
            seg, _, shape = self.page.decode(data, s)
            seg = seg.reshape(shape[1:])[: min(self.rps, self.H - s * self.rps)]
            parts.append(seg)
        arr = np.concatenate(parts, 0)
        top = s0 * self.rps
        out[a - y0:b - y0] = self._to_rgb(arr[a - top:b - top])
        return out

    def close(self): self.tf.close()

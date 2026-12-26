"""BatchNorm を、学習時 (bs=1) と同じ「画像 1 枚ごとの統計」で計算する。推論時に全体の平均統計を使うと、白黒やパレットなど平均から外れた画像で学習時と食い違う (eda/bn_test.py)。"""
import torch
import torch.nn.functional as F


def _fwd(self, z):
    v, mu = torch.var_mean(z.float(), (2, 3), unbiased=False, keepdim=True)          # バッチ内の画像ごと
    return ((z.float() - mu) / torch.sqrt(v + self.eps) * self.weight[None, :, None, None] + self.bias[None, :, None, None]).to(z.dtype)


def set_img_bn(model, on=True):
    for x in model.modules():
        if isinstance(x, torch.nn.BatchNorm2d):
            x.forward = _fwd.__get__(x) if on else type(x).forward.__get__(x)
    return model

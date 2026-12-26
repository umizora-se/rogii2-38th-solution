"""重みの平均 (モデルスープ)。usage: python3 eda/soup.py <出力フォルダ名> <土台の ckpt> <混ぜる ckpt[:重み]> ...   土台に無い部品は土台のもの、混ぜる側に無い部品は土台のものを使う"""
import sys, os, json, shutil, torch
out, base, rest = sys.argv[1], sys.argv[2], sys.argv[3:]; L = lambda f: torch.load(f, map_location='cpu', weights_only=False)['model']; b = L(base); bw = float(os.environ.get("BW", 1)); acc = {k: bw * v.double() if v.dtype.is_floating_point else v for k, v in b.items()}; W = {k: bw for k in b}
for r in rest:
    f, _, w = r.partition(':'); w = float(w or 1); m = L(f); n = 0
    for k, v in acc.items():
        if v.dtype.is_floating_point and k in m and m[k].shape == v.shape: acc[k] += w * m[k].double(); W[k] += w; n += 1
    print(f, 'keys', n, '/', len(acc))
sd = {k: (v / W[k]).to(b[k].dtype) if v.dtype.is_floating_point else v for k, v in acc.items()}; os.makedirs(f'runs/{out}', exist_ok=True); torch.save({'model': sd, 'step': 0, 'score': -1}, f'runs/{out}/last.pt'); shutil.copy(os.path.join(os.path.dirname(base), 'args.json'), f'runs/{out}/args.json'); print('wrote', out)

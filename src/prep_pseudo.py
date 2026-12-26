"""提出ファイル (モデルの予測) をテスト坑井の擬似ラベルに変換する。zone は画像全体。
usage: python3 src/prep_pseudo.py subs/xxx/submission.csv.zip data/pseudo/v1  ->  <out>/{id}.npz と <out>/wells.csv (id,path)"""
import sys, os, json, glob, numpy as np, pandas as pd, tifffile
from multiprocessing import Pool
sys.argv, (src, out) = sys.argv[:1] + ['data'], sys.argv[1:3]
from prep_targets import curve_rows
os.makedirs(out, exist_ok=True)
paths = {os.path.basename(p)[:-4]: p for p in glob.glob('data/test_images_*/*.tif')}

def one(r):
    i, cs = r
    try: H, W = tifffile.TiffFile(paths[i]).pages[0].shape[:2]
    except Exception:
        from PIL import Image; Image.MAX_IMAGE_PIXELS = None; W, H = Image.open(paths[i]).size
    Y0, N, X = [], [], []
    for c in json.loads(cs):
        res = curve_rows(c)
        if res is None: continue
        Y0.append(res[0]); N.append(len(res[1])); X.append(res[1])
    np.savez_compressed(os.path.join(out, f'{i}.npz'), y0=np.array(Y0, np.int32), n=np.array(N, np.int32),
                        x=np.concatenate(X) if X else np.zeros(0, np.int16), zone=np.array([[0, 0, W, H]], np.float32))
    return i, len(Y0)

if __name__ == '__main__':
    df = pd.read_csv(src, dtype={'id': str})
    with Pool(8) as p: res = p.map(one, list(zip(df.id, df.curves)), chunksize=8)
    pd.DataFrame([(i, paths[i]) for i, n in res if n > 0], columns=['id', 'path']).to_csv(os.path.join(out, 'wells.csv'), index=False)
    print('wells', len(res), 'with curves', sum(n > 0 for _, n in res), 'curves/well', np.mean([n for _, n in res]))

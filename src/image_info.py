"""学習・テストの TIFF のタグを読み、坑井ごとの大きさと画像形式を runs/img_info.csv に保存する。画素は読まない。
usage: python3 src/image_info.py [data] [runs/img_info.csv]"""
import csv, os, sys
from pathlib import Path
import tifffile


def row(path, part):
    with tifffile.TiffFile(path) as tf:
        p = tf.pages[0]; bits = p.bitspersample
        return dict(id=path.stem, W=p.imagewidth, H=p.imagelength, ch=p.samplesperpixel, bits=bits[0] if isinstance(bits, tuple) else bits,
                    comp=p.compression.name, photo=p.photometric.name, mb=round(os.path.getsize(path) / 1e6, 6), part=part)


def main(data='data', out='runs/img_info.csv'):
    data = Path(data)
    with open(data / 'train_manifest.csv') as f: train = [(r['id'], r['part']) for r in csv.DictReader(f)]
    rows = [row(data / f'train_images_{part}' / f'{i}.tif', part) for i, part in train]
    rows += [row(p, 'test') for p in sorted(data.glob('test_images_0[12]/*.tif'))]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('IMAGE INFO', len(rows), out, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])

"""学習済みのモデルから、最終提出 ens_all_dino_pixtag と同じ手順でテストの提出ファイルを作る。

usage:
  python3 predict.py --assets work-train --check
  python3 predict.py --assets work-train --gpu 0 --work work-predict
"""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys

from verify import verify

HERE = Path(__file__).resolve().parent
MAIN = {"pa_all": "in:pi:vt", "w2048_all": "in:vt", "dino_w2048": "in:pi:vt"}
EXTRA = ("cnxt_clean_ft", "cnxt_fine_ftlong", "cnxt_w1536_ft",
         "cnxt_w1536_ft_s7", "cnxt_w1536_ftlong2_pl", "r34_w1536_ft")
CAND = "runs/cand2_x6"
LINES = "runs/cand2_x6dstb"
BRK = "runs/brk_r18"
HEDGE = "runs/hedge/test_x6dstb"
CUTS = f"{BRK}/cuts2_test_x6dstb.pkl"
OUTPUT = "subs/test_x6dstb_full"
SEL = "runs/dense1/sel_test_x6.pkl"
GAIN = "runs/seg_t14/big_gain_test_x6.pkl"
SAMPLE = "data/sample_submission.csv"


def models():
    for name in (*MAIN, *EXTRA):
        ck = f"runs/{name}/" + ("ema.pt" if name in MAIN else "best.pt")
        for flip in ("", ":flip"):
            flags = flip + (":" + MAIN[name] if name in MAIN else "")
            yield name + flags.replace(":", "_"), ck + flags


SPECS = dict(models())
MEMBERS = list(SPECS)[:2 * len(MAIN)]


def inputs(start):
    common = ["data/metric.py", SAMPLE, "data/test_images_01", "data/test_images_02",
              "runs/img_info.csv", "runs/jump_model.pkl", "runs/relink2/model.pkl"]
    if start != "full":
        common += [f"subs/cache/{m}" for m in (MEMBERS if start == "write" else SPECS)]
    if start == "write":
        return common + [CUTS, f"{HEDGE}/lines_test.pkl"]
    if start == "full":
        common += [spec.split(":")[0] for spec in list(SPECS.values())[::2]]
        common += [f"runs/{name}/args.json" for name in (*MAIN, *EXTRA)]
        common += [f"{BRK}/last.pt"]
    else:
        common += [f"subs/cache_tail/{m}" for m in MEMBERS] + [f"{BRK}/pred_test.pkl"]
    common += ["runs/cand2/models_v2.pkl"]
    if start == "post":
        return common + [f"{CAND}/test.pkl", SEL, GAIN]
    return common + ["runs/dense1/ema.pt", "runs/dense2/ema.pt", "runs/e14_taglong/last.pt",
                     "runs/cand2_v4/b12_choice.pkl", "runs/dense1/feat_b12.pkl",
                     "runs/seg_d2/b12", "runs/seg_t14/b12"]


def check(root, start):
    missing = [path for path in inputs(start) if not (root / path).exists()]
    if missing:
        raise SystemExit("Missing inputs\n" + "\n".join(missing))
    with (root / SAMPLE).open() as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    images = [p.stem for p in root.glob("data/test_images_*/*.tif")]
    if not ids or len(set(ids)) != len(ids) or sorted(ids) != sorted(images):
        raise SystemExit("The test images do not match the submission IDs")
    manifest = root / "data/train_manifest.csv"
    if manifest.exists():
        with manifest.open() as f:
            n_b12 = sum(r["part"] == "b12" for r in csv.DictReader(f))
    else:
        n_b12 = 415
    with (root / "runs/img_info.csv").open() as f:
        heights = {r["id"]: int(r["H"]) for r in csv.DictReader(f) if r["part"] == "test"}
    tail = [i for i in ids if heights[i] > 1600 and (heights[i] - 1) % 1600 < 200]
    for path in inputs(start):
        if path.startswith("subs/"):
            required = tail if path.startswith("subs/cache_tail") else ids
            absent = set(required) - {p.stem for p in (root / path).glob("*.pkl")}
            if absent:
                raise SystemExit(f"{path} is missing {len(absent)} wells")
        if path.endswith("/b12") and len(list((root / path).glob("*.pkl"))) != n_b12:
            raise SystemExit(f"Unexpected number of b12 features in {path}")
    print(f"Inputs OK ({len(ids)} wells, {len(tail)} tail windows)", flush=True)
    return min(tail or ids, key=heights.get)    # --smoke で使う坑井: 下端の推論を含む最小の坑井 (なければ最小の坑井)


def prepare(root, work, start, single):
    # 既存の実験ディレクトリに出力しない。入力ファイルだけをリンクする。
    if work.exists():
        raise SystemExit("The work directory exists. Use a new directory with --work")
    work.mkdir(parents=True)
    for folder in ("src", "eda"):
        shutil.copytree(HERE / folder, work / folder,
                        ignore=shutil.ignore_patterns("__pycache__", "*.so"))
    for path in inputs(start):
        dest = work / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if single and path == SAMPLE:
            dest.write_text(f"id,curves\n{single},[]\n")
        elif single and path.startswith("data/test_images"):
            dest.mkdir()
            image = root / path / f"{single}.tif"
            if image.exists():
                (dest / image.name).symlink_to(image)
        else:
            dest.symlink_to(root / path)
    for directory in (CAND, LINES, HEDGE, BRK, "subs"):
        (work / directory).mkdir(parents=True, exist_ok=True)


def run(args):
    root = args.assets.resolve()
    work = args.work.resolve()
    start = args.start
    if args.smoke and start != "full":
        raise SystemExit("--smoke works only with --start full")
    single = check(root, start)
    if args.check:
        return
    env = os.environ.copy()
    for key in ("N", "LIMIT", "REV", "FLIP", "ADD", "EXTRA", "PSEL", "MODEL", "RL2",
                "RTH", "SPLIT", "SEGPKL", "BCH", "BRK_V", "MODE", "CAP", "FULL"):
        env.pop(key, None)
    env.update(PART="test", OUT=CAND, OMP_NUM_THREADS="1", MEMBERS=",".join(MEMBERS),
               TAILM=",".join(MEMBERS), EXTRAS=",".join(EXTRA), NP="14", NW="8",
               CUDA_VISIBLE_DEVICES=str(args.gpu) if start in ("full", "cached") else "",
               PYTHONDONTWRITEBYTECODE="1")

    def python(*cmd, **options):
        print("+", *cmd, flush=True)
        subprocess.run([sys.executable, *cmd], env={**env, **options}, cwd=work, check=True)

    if start in ("full", "cached"):
        subprocess.run([sys.executable, "-c", """
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA cannot use the selected local GPU")
print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
"""], env=env, check=True)
    prepare(root, work, start, single if args.smoke else None)
    if start == "full":
        subprocess.run(["cc", "-O3", "-fPIC", "-shared", "src/c/vit.c",
                        "-o", "src/c/vit.so", "-lm"], cwd=work, check=True)
        # 1 モデルずつ通常画像と左右反転画像を処理して VRAM 使用量を抑える。
        specs = list(SPECS.values())
        for i in range(0, len(specs), 2):
            python("src/cache_test.py", "--batch", "1" if i < len(MEMBERS) else "2",
                   "--members", *specs[i:i+2])
        python("src/cache_tail.py", "--rem", "200", "--mem_frac", ".8",
               "--members", *specs[:len(MEMBERS)])
        python("src/brk.py", "pred", BRK, "test")
    if start in ("full", "cached"):
        python("eda/cand2.py", "test", NP="12")
        python("src/choose.py", "none")
        feat = "runs/dense1/feat_test_x6.pkl"
        python("src/dense.py", "feat", "runs/dense1/ema.pt", "test", CAND, feat, MF=".6")
        python("eda/dense_apply.py", "runs/dense1/feat_b12.pkl", feat, SEL,
               TCH=f"{CAND}/test_choice.pkl", NP="10")
        env.update(SELPKL=SEL, FLIP="1", MF=".6")
        python("src/seg_dense.py", "runs/dense2/ema.pt", "runs/seg_d2/test_x6")
        python("src/seg_tag.py", "runs/e14_taglong/last.pt", "runs/seg_t14/test_x6")
        if args.smoke:
            print(f"GPU smoke OK ({single})")
            return
        python("eda/seg_apply.py", "runs/seg_d2/b12", "runs/seg_d2/test_x6", GAIN, "3",
               "runs/seg_t14/b12,runs/seg_t14/test_x6", BIG="1", NP="15")
    if start != "write":
        (work / LINES / "test.pkl").symlink_to(work / CAND / "test.pkl")
        python("src/submit_trace.py", "lines", OUT=LINES, SELPKL=SEL, SEGPKL=GAIN)
        lines = f"{LINES}/lines_test.pkl"
        python("eda/brk_cuts2.py", BRK, "test", lines, "0.7", "1", "0")
        (work / BRK / "cuts2_test_0.7_1_0.pkl").rename(work / CUTS)
        python("eda/tail_fix2.py", lines, "test", f"{HEDGE}/tail.pkl", "200", "uni", FULL="1")
        python("eda/hedge.py", f"{HEDGE}/tail.pkl", f"{HEDGE}/lines_test.pkl", "6", "m")
    python("src/submit_trace.py", "write", OUTPUT, "--plain", OUT=HEDGE, SPLIT=CUTS)
    verify(work / OUTPUT / "submission.csv.zip", root / SAMPLE, args.exact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="data, runs, subs の親")
    parser.add_argument("--work", type=Path, default=HERE / "work-full")
    parser.add_argument("--gpu", type=int, default=0, help="ローカル CUDA GPU 番号")
    parser.add_argument("--start", choices=["full", "cached", "post", "write"], default="full")
    parser.add_argument("--check", action="store_true", help="入力だけを点検")
    parser.add_argument("--smoke", action="store_true", help="短い 1 坑井で GPU 推論を確認")
    parser.add_argument("--exact", action="store_true", help="元の CSV との一致を必須にする")
    run(parser.parse_args())

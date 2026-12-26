"""コンペの配布データだけから、最終提出 ens_all_dino_pixtag の全モデルを学習し、テストを推論する。

usage:
  python3 train.py --check                                  # 配布データ (既定は ./data) の点検だけ
  python3 train.py --gpu 0 --work work-train                # 学習から提出ファイルまで (RTX 5080 で 1 週間以上)
  python3 train.py --gpu 0 --profile smoke --work work-smoke   # 縮小版で全工程を約 1 時間で通す

学習から外す坑井の一覧は configs/exclude_*.csv (坑井 ID だけ)。--exclude-dir に 3 つそろっていれば使い、
1 つもなければ全坑井で学習する。
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import tifffile

from predict import EXTRA
from verify import verify

ROOT = Path(__file__).resolve().parent
PARTS = [f"b{i:02d}" for i in range(1, 13)]
CONFIG = json.loads((ROOT / "configs/training.json").read_text())
EXCLUDE = ("exclude_shift.csv", "exclude_all.csv", "exclude_mismatch.csv")
SAMPLE = "sample_submission.csv"
# 縮小版: 学習バッチごとの坑井数 (b12 は 5 分割の検証に使うので多め) とテストの坑井数
SMOKE_WELLS, SMOKE_B12, SMOKE_TEST = 3, 10, 3
csv.field_size_limit(1 << 30)


def validate(data, profile):
    required = ["metric.py", SAMPLE, "train_manifest.csv", "test_images_01", "test_images_02"]
    required += [f"train_curves_{p}.csv" for p in PARTS] + [f"train_images_{p}" for p in PARTS]
    missing = [p for p in required if not (data / p).exists()]
    if missing:
        raise SystemExit("Missing competition files\n" + "\n".join(missing))
    with (data / "train_manifest.csv").open() as f:
        train = list(csv.DictReader(f))
    with (data / SAMPLE).open() as f:
        test = [r["id"] for r in csv.DictReader(f)]
    if len({r["id"] for r in train}) != 5913 or len(set(test)) != 1000:
        raise SystemExit("train_manifest.csv and sample_submission.csv do not have the distributed number of IDs")
    for row in train:
        image = data / f"train_images_{row['part']}" / f"{row['id']}.tif"
        if not image.is_file() or not image.stat().st_size:
            raise SystemExit(f"Missing training image {image}")
    if sorted(test) != sorted(p.stem for p in data.glob("test_images_0[12]/*.tif")):
        raise SystemExit("The test images do not match sample_submission.csv")
    print("Raw data OK (5913 train, 1000 test)", flush=True)
    return required


def needs_tail(image):
    """最後の 1,600 行の区間が 200 行以下なら、推論のときに画像の下端にそろえて推論し直す (predict.py と同じ条件)。"""
    with tifffile.TiffFile(image) as tif:
        height = tif.pages[0].shape[0]
    return height > 1600 and (height - 1) % 1600 < 200


def link_data(data, dest, required, profile):
    """作業先の data/ を作る。full は配布物へのリンク、smoke は少数の坑井だけの縮小版。"""
    if profile == "full":
        for name in required:
            (dest / name).symlink_to(data / name)
        return
    (dest / "metric.py").symlink_to(data / "metric.py")
    for p in PARTS:
        (dest / f"train_images_{p}").symlink_to(data / f"train_images_{p}")
    with (data / "train_manifest.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    keep, count = [], {}
    for r in rows:
        if count.get(r["part"], 0) < (SMOKE_B12 if r["part"] == "b12" else SMOKE_WELLS):
            keep.append(r)
            count[r["part"]] = count.get(r["part"], 0) + 1
    ids = {r["id"] for r in keep}
    with (dest / "train_manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(keep)
    for p in PARTS:
        with (data / f"train_curves_{p}.csv").open(newline="") as src, (dest / f"train_curves_{p}.csv").open("w", newline="") as out:
            reader, writer = csv.reader(src), csv.writer(out)
            head = next(reader)
            writer.writerow(head)
            writer.writerows(r for r in reader if r[head.index("id")] in ids)
    images = {p.stem: p for p in data.glob("test_images_0[12]/*.tif")}
    with (data / SAMPLE).open(newline="") as f:
        test = [r["id"] for r in csv.DictReader(f)]
    # 小さい画像を選んで時間を短くする。画像の下端で推論し直す工程も通すため、その対象を 1 本含める
    test = sorted(test, key=lambda i: images[i].stat().st_size)
    tail = next(i for i in test if needs_tail(images[i]))
    test = [tail] + [i for i in test if i != tail][:SMOKE_TEST - 1]
    (dest / SAMPLE).write_text("id,curves\n" + "".join(f"{i},[]\n" for i in sorted(test)))
    for d in ("test_images_01", "test_images_02"):
        (dest / d).mkdir()
    for i in test:
        (dest / images[i].parent.name / images[i].name).symlink_to(images[i])
    print(f"Smoke data: {len(keep)} train wells, {len(test)} test wells", flush=True)


def exclusions(folder):
    """学習から外す坑井の一覧を探す。3 つそろっていればその場所を、1 つもなければ None を返す。"""
    found = [name for name in EXCLUDE if (folder / name).is_file()]
    if found and len(found) < len(EXCLUDE):
        raise SystemExit(f"Missing in {folder}: {', '.join(sorted(set(EXCLUDE) - set(found)))}")
    if not found:
        print(f"Note: no exclusion lists in {folder}, so every well is used for training (the training data differs from the final submission)", flush=True)
        return None
    return folder


def setup(data, work, profile, resume, required, exclude):
    files = [ROOT / n for n in ("train.py", "predict.py", "verify.py")] + sorted((ROOT / "configs").iterdir())
    if exclude:
        files += [exclude / name for name in EXCLUDE]
    for d in ("src", "eda"):
        files.extend(sorted((ROOT / d).rglob("*.py")))
    files += sorted((ROOT / "src/c").glob("*.c"))
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.read_bytes())
    identity = dict(data=str(data), profile=profile, code=digest.hexdigest(), exclude=bool(exclude))
    state = work / ".pipeline.json"
    if work.exists():
        if not resume or not state.is_file() or json.loads(state.read_text()) != identity:
            raise SystemExit("The work directory exists. Use another --work, or add --resume with the same data, settings and code")
        return
    if resume:
        raise SystemExit("No work directory to resume")
    work.mkdir(parents=True)
    for name in ("data", "runs", "subs", "done"):
        (work / name).mkdir()
    for name in ("src", "eda"):
        shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    for name in EXCLUDE:
        if exclude:
            shutil.copy(exclude / name, work / "runs" / name)
        else:
            (work / "runs" / name).write_text("id\n")     # 空の一覧: どの坑井も外さない
    link_data(data, work / "data", required, profile)
    state.write_text(json.dumps(identity))


def options(config):
    args = []
    for key, value in config.items():
        if value is False or value == "":
            continue
        args.append("--" + key)
        if value is not True:
            args.append(str(value))
    return args


def shrink(config):
    """縮小版の学習設定: 工程は同じで、ステップ数と検証の坑井数だけを小さくする。
    200 ステップあれば、後段の工程に渡す曲線の候補が出る (それより短いと候補が 0 本になり、後段を確かめられない)。"""
    c = dict(config, steps=200, val_every=100, val_wells=2, log_every=50)
    if c.get("stop_at"):
        c["stop_at"] = 100
    return c


class Pipeline:
    def __init__(self, work, gpu, profile):
        self.work, self.gpu, self.smoke = work, gpu, profile == "smoke"
        self.env = os.environ.copy()
        for key in ("PART", "OUT", "EXTRAS", "MEMBERS", "LIMIT", "N", "MEMFRAC", "FLIP",
                    "SELPKL", "NP", "NW", "XT", "RL", "RL2", "MODEL", "BRK_V", "PARTS",
                    "BW", "MF", "REV", "SEGPKL", "SPLIT", "BIG", "TRACE", "ADD", "TAILM"):
            self.env.pop(key, None)
        self.env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1",
                        PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")

    def steps(self, n):
        # 縮小版は検出モデルと同じ 200 ステップ (継ぎ目の検出器は学習率の立ち上げに 5% を使うので、短すぎると 0 で割る)
        return 200 if self.smoke else n

    def step(self, label, script, *args, **env):
        done = self.work / "done" / label
        if done.exists():
            print("skip", label, flush=True)
            return
        cmd = [sys.executable, str(script), *map(str, args)]
        print(f"[{label}]", *cmd, flush=True)
        subprocess.run(cmd, cwd=self.work, check=True, env={**self.env, **env})
        done.touch()

    def train(self, name):
        config = shrink(CONFIG[name]) if self.smoke else CONFIG[name].copy()
        out = self.work / "runs" / name
        if (out / "last.pt").exists():
            config["resume"] = f"runs/{name}/last.pt"
        self.step(name, "src/train.py", "--out", f"runs/{name}", *options(config))
        # 途中で止めた段階は、元の実験と同じファイル名で次の段階に渡す
        if name == "cnxt_proto_mix" and not (out / "step20000.pt").exists():
            (out / "step20000.pt").symlink_to("last.pt")
        if name == "dino_tiny" and not (out / "ema80k.pt").exists():
            (out / "ema80k.pt").symlink_to("ema.pt")

    def cache(self, part, names, label):
        args = [] if part == "test" else ["--part", part]
        specs = [f"runs/{m}/best.pt{flip}" for m in names for flip in ("", ":flip")]
        self.step(f"{label}-{part}", "src/cache_test.py", *args, "--batch", 1, "--members", *specs)

    def full(self):
        # 1. 正解の前処理と画像の情報
        self.step("targets", "src/prep_targets.py", "data")
        self.step("metadata", "src/image_info.py")
        # 2. 最初の検出モデルと、擬似ラベルを作る教師
        for name in ("v1cfg_100k", "cnxt_100k", "r34_w1536_ft", "cnxt_w1536_ft",
                     "cnxt_w1536_ft_s7", "cnxt_w1536_ftlong", "cnxt_w1536_ftlong_s23"):
            self.train(name)
        long = "cnxt_w1536_ftlong"
        teacher = [long, "cnxt_w1536_ft", "cnxt_w1536_ft_s7", "r34_w1536_ft"]
        for part in ("b12", "test"):
            self.cache(part, teacher, "teacher")
        votes = [m + suffix for suffix in ("", "_flip") for m in [long, *teacher]]
        self.step("teacher-features", "eda/rescore.py", "--members", *votes,
                  "--out", "runs/rescore_long", "--features-only")
        self.step("teacher-predict", "src/rescore_submit.py", "--out", "subs/ens_long_rescore",
                  "--members", *votes, "--feats", "runs/rescore_long/feats.pkl")
        self.step("pseudo", "src/prep_pseudo.py", "subs/ens_long_rescore/submission.csv.zip", "data/pseudo/v1")
        # 3. 横飛びの判定、採点モデル、つなぎ直しモデル (CPU)
        for part in PARTS:
            self.cache(part, [long, long + "_s23"], "scorer")
        self.step("jumps", "eda/jump_model.py")
        for part in PARTS:
            self.step("candidates-" + part, "eda/cand2.py", part)
        self.step("score", "eda/scorer2_fit.py")
        self.step("relink-data", "eda/relink_data2.py", *PARTS[5:11])
        self.step("relink", "eda/fit_relink.py")
        # 4. 補助モデル、目印つきのモデル A・C の系統、全データでの追加学習
        for name in ("cnxt_clean_ft", "cnxt_fine_ftlong", "cnxt_w1536_ftlong2_pl", "cnxt_w2048_ft"):
            self.train(name)
        self.step("embed", "src/embed_pilot.py", "--out", "runs/embed_pilot", "--steps", self.steps(8000))
        for name in ("cnxt_proto_head", "cnxt_proto_mix", "cnxt_proto_arc"):
            self.train(name)
        self.step("soup", "eda/soup.py", "soup_parc2", "runs/cnxt_proto_arc/last.pt",
                  "runs/cnxt_w2048_ft/best.pt")
        self.step("dino-init", "src/dino_init.py")
        for name in ("e6_wide", "e14_taglong", "dino_tiny", "pa_all", "w2048_all", "dino_w2048"):
            self.train(name)
        # 5. 継ぎ目の検出器と、ピクセルの本数モデル
        (self.work / "runs/brk").mkdir(exist_ok=True)
        self.step("break-data", "eda/brk_data.py", *PARTS[:-1])
        self.step("break", "src/brk.py", "train", "runs/brk_r18", "--steps", self.steps(6000), "--seed", 0)
        self.step("dense1", "src/dense.py", "train", "runs/dense1", self.steps(24000))
        self.step("dense2", "src/dense.py", "train", "runs/dense2", self.steps(48000),
                  "runs/e14_taglong/ema.pt", 2, .0001, 5)
        self.features()

    def features(self):
        """後段の補正モデルの教材を b12 で作る。b12 を学習していない版の検出モデル (A・B の前段階) を使う。"""
        subprocess.run(["cc", "-O3", "-fPIC", "-shared", "src/c/vit.c", "-o",
                        "src/c/vit.so", "-lm"], cwd=self.work, check=True)
        specs = [f"runs/{name}/{ckpt}{flip}{flags}"
                 for name, ckpt, flags in (("cnxt_proto_arc", "last.pt", ":in:pi:vt"),
                                            ("cnxt_w2048_ft", "best.pt", ":in:vt"))
                 for flip in ("", ":flip")]
        members = [s.split("/")[1] + s[s.index(":"):].replace(":", "_") for s in specs]
        self.step("v4", "src/cache_test.py", "--part", "b12", "--batch", 1, "--members", *specs)
        self.cache("b12", EXTRA, "support")
        env = dict(PART="b12", MEMBERS=",".join(members), EXTRAS=",".join(EXTRA), OUT="runs/cand2_v4")
        self.step("v4-candidates", "eda/cand2.py", "b12", **env)
        self.step("v4-choice", "src/choose.py", "none", **env)
        feat = "runs/dense1/feat_b12.pkl"
        self.step("pixels", "src/dense.py", "feat", "runs/dense1/ema.pt", "b12", env["OUT"], feat)
        self.step("select", "eda/dense_stack.py", feat, "runs/dense1/s")
        env.update(SELPKL="runs/dense1/s_sel_avg.pkl", FLIP="1", MF=".6", NW="8")
        self.step("seg", "src/seg_dense.py", "runs/dense2/ema.pt", "runs/seg_d2/b12", **env)
        self.step("tag", "src/seg_tag.py", "runs/e14_taglong/last.pt", "runs/seg_t14/b12", **env)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="コンペの配布ファイルを展開したディレクトリ")
    parser.add_argument("--work", type=Path, default=ROOT / "work-train", help="学習結果と中間ファイルの保存先")
    parser.add_argument("--gpu", type=int, default=0, help="ローカル CUDA GPU 番号")
    parser.add_argument("--profile", choices=["full", "smoke"], default="full",
                        help="full: 元の設定で学習する。smoke: 少数の坑井と短い学習で全工程を確認する")
    parser.add_argument("--resume", action="store_true", help="中断した作業先の続きから実行する")
    parser.add_argument("--check", action="store_true", help="配布データの点検だけを行う")
    parser.add_argument("--train-only", action="store_true", help="テストの推論を行わない")
    parser.add_argument("--exclude-dir", type=Path, default=ROOT / "configs",
                        help="学習から外す坑井の一覧 exclude_*.csv を置いたディレクトリ")
    args = parser.parse_args()
    data, work = args.data.resolve(), args.work.resolve()
    required = validate(data, args.profile)
    if args.check:
        return
    exclude = exclusions(args.exclude_dir.resolve())
    runner = Pipeline(work, args.gpu, args.profile)
    subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.get_device_name(0), torch.__version__)"],
                   env=runner.env, check=True)
    setup(data, work, args.profile, args.resume, required, exclude)
    runner.full()
    if args.train_only:
        print("TRAINING DONE", work, flush=True)
        return
    target = work / "inference"
    if not (work / "done/inference").exists() and target.exists():
        shutil.rmtree(target)            # 書きかけの推論結果を新しい推論と混ぜない
    runner.step("inference", ROOT / "predict.py", "--assets", work, "--work", target, "--gpu", args.gpu)
    out = target / "subs/test_x6dstb_full/submission.csv.zip"
    verify(out, work / "data" / SAMPLE)
    print("SUBMISSION", out, flush=True)


if __name__ == "__main__":
    main()

# ROGII 2: Wellbore Curve Tracing — 38th Place Solution

## Competition

[ROGII 2: Wellbore Curve Tracing](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing) was a Kaggle competition hosted by ROGII (November 17, 2026 23:43 – December 20, 2026 23:00 UTC, 725 teams). See the competition page for details.

## Competition data

Under the [competition rules](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing/rules) (B.4 and C.18), the competition data, including the code provided with it, may be used only for non-commercial purposes and may not be redistributed.

- This repository does not contain the dataset, the code provided by the competition, or any files derived from the data (weights, predictions, submissions). The only exception is the lists of training wells excluded from training (`configs/exclude_*.csv`), which contain well IDs only. Download the data from the [data page](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing/data).
- The only pretrained weights used are the ones freely available through timm and segmentation-models-pytorch (ImageNet weights, and for model C `convnext_tiny.dinov3_lvd1689m` under the DINOv3 license).

## About this solution

This is the code for my 38th place solution. It retrains the final submission `ens_all_dino_pixtag` from the competition data alone, runs inference on the test set and writes `submission.csv.zip`. For details of the method, see the [writeup](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing/writeups/38th-place-solution-query-based-curve-detection-f).

| Metric | Private | Public |
|---|---:|---:|
| Curve-PQ | **0.9046** (38th / 725 teams) | 0.8950 (48th) |

Three query-based curve detectors (two ConvNeXt-Tiny models and one ConvNeXt-Tiny pretrained with DINOv3), in which each query owns one curve, are combined in a curve-level ensemble. LightGBM-based candidate selection, segment relinking and splitting at section breaks then refine the result.

1. [Repository layout](#repository-layout)
2. [Requirements](#requirements)
3. [Reproducing the submission](#reproducing-the-submission)
4. [Inference only](#inference-only)
5. [Training pipeline](#training-pipeline)
6. [Inference pipeline](#inference-pipeline)
7. [Checking the output](#checking-the-output)
8. [Troubleshooting](#troubleshooting)

## Repository layout

```text
.
├── train.py            trains every model from the competition data, then runs inference on the test set
├── predict.py          writes the test submission from trained models
├── verify.py           checks the format of a submission ZIP
├── LICENSE             Apache License 2.0
├── configs/
│   ├── training.json   training settings of the 20 detectors (same values as the original args.json files)
│   └── exclude_*.csv   IDs of wells excluded from training
├── src/                models, training, inference and post-processing
├── eda/                candidate features, LightGBM training and application, section-break and last-window fixes
├── tests/              unit tests that need neither the competition data nor a GPU
└── data/               the competition data (download it yourself; never publish it)
```

`train.py` and `predict.py` copy `src/` and `eda/` into the directory given by `--work` and run each script there in order. All outputs, such as weights, predictions and submissions, are written to that directory, never to the repository itself. You do not need to run the scripts one by one.

## Requirements

| Item | Details |
|---|---|
| OS | Linux (I used Ubuntu on WSL2) |
| GPU | One NVIDIA GPU with at least 16 GB of memory (I used an RTX 5080) |
| Software | An NVIDIA driver that supports CUDA 12.8, Python 3.10, a C compiler (`cc`), the OpenMP runtime, `unzip` |
| Disk | About 270 GiB in total: about 101 GiB for the extracted data, about 100 GiB for training and about 60 GiB for inference. Extra space for the downloaded ZIP is needed while extracting it |
| Network | Needed to download the data and, on the first training run, the pretrained weights from the Hugging Face Hub and elsewhere |
| Kaggle | An account that has accepted the competition [rules](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing/rules) |

## Reproducing the submission

Run every command below from the top-level directory of the repository.

### 1. Set up the repository and the Python environment

```bash
git clone https://github.com/umizora-se/rogii2-38th-solution.git
cd rogii2-38th-solution
nvidia-smi -L                # is the GPU visible?
cc --version                 # is a C compiler available?
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m pip install -r requirements.txt
python3 -m pip check
python3 -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
```

Package versions are listed in [requirements.txt](requirements.txt). The C compiler builds [vit.c](src/c/vit.c), which is used at inference. In a new terminal, run `source .venv/bin/activate` again.

### 2. Download the competition data

Accept the rules on the competition [data page](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing/data), then download the data with the Kaggle API. Create an API token with "Create New Token" on your Kaggle Settings page and save it as `~/.kaggle/kaggle.json`.

```bash
python3 -m pip install kaggle
chmod 600 ~/.kaggle/kaggle.json
kaggle competitions download -c rogii-2-wellbore-curve-tracing -p data
unzip -q data/rogii-2-wellbore-curve-tracing.zip -d data
rm data/rogii-2-wellbore-curve-tracing.zip     # the ZIP can be deleted once extracted
```

After extraction the directory looks like this. Keep the file and directory names as distributed. Other files (such as `train_masks_*`) may be present as well. `data/` is excluded from the repository by `.gitignore`.

```text
data/
├── metric.py
├── sample_submission.csv
├── train_manifest.csv
├── train_curves_b01.csv … train_curves_b12.csv
├── train_images_b01/ … train_images_b12/      *.tif
└── test_images_01/, test_images_02/           *.tif
```

`b01`–`b12` are the 12 batches of the training data. During development I validated on the 12th batch (415 wells, "b12" below) and trained on the remaining b01–b11 (5,498 wells). In the final version, models A and B were additionally fine-tuned on all batches, including b12.

If you put the data somewhere else, pass `--data <that directory>` to the commands below.

### 3. Check the data

This checks for missing files and the number of wells (5,913 training, 1,000 test). It does not use the GPU.

```bash
python3 train.py --check
```

If it prints `Raw data OK (5913 train, 1000 test)`, the data is ready.

### 4. Run every step on a small subset first

Full training takes a long time, so first check your environment with the smoke profile. It uses only 3 wells per training batch (10 for b12) and 3 test wells (one of which needs the bottom-aligned re-inference of the last window), trains each model for 200 steps and runs every step and the inference in the same order as the full run. The scores are meaningless. It takes about 1.5 hours on an RTX 5080 and uses about 21 GiB in the work directory.

```bash
python3 train.py --gpu 0 --profile smoke --work work-smoke
```

It succeeded if the last line is `SUBMISSION …/work-smoke/inference/subs/test_x6dstb_full/submission.csv.zip`. You can delete `work-smoke/` afterwards.

### 5. Run full training and inference

```bash
set -o pipefail
python3 -u train.py --gpu 0 --work work-train 2>&1 | tee work-train.log
```

When training finishes, inference on the 1,000 test wells starts automatically. **The submission is saved as `work-train/inference/subs/test_x6dstb_full/submission.csv.zip`.** Add `--train-only` to skip inference.

- With several GPUs, choose the CUDA device with `--gpu 1` and so on. Only that GPU is visible to the child processes, and the GPU steps run one after another.
- If you share the GPU with other jobs, check its free memory before starting. Training is configured to fit in 16 GB on one GPU.

### 6. Check the submission

```bash
python3 verify.py work-train/inference/subs/test_x6dstb_full/submission.csv.zip --sample data/sample_submission.csv
```

If the format is valid, it prints `1000 wells, SHA-256 …` (see [Checking the output](#checking-the-output)). To get a score, you can submit it with `kaggle competitions submit -c rogii-2-wellbore-curve-tracing -f <path to the ZIP> -m "<message>"`, if late submissions are open on the competition page.

### Resuming after an interruption

Each step leaves a marker in `work-train/done/` when it finishes. Rerunning the same command with `--resume` skips the finished steps and resumes an unfinished detector from its last saved `last.pt`.

```bash
python3 -u train.py --gpu 0 --work work-train --resume 2>&1 | tee -a work-train.log
```

You can resume only if the data location, `--profile`, the presence of the exclusion lists, and the code and settings are all the same as before. If you changed the code, start again with a new `--work`.

## Inference only

Pass the work directory of a finished training run (`work-train`) as `--assets`, and a directory that does not exist yet as `--work`.

```bash
python3 predict.py --assets work-train --check
python3 predict.py --assets work-train --gpu 0 --work work-predict
```

`--check` verifies that the required weights and features are present and checks the test image IDs. `--smoke` runs detection and feature extraction on one short well only, to check that the weights load and CUDA works (it does not write a submission).

### Starting from an intermediate step

If you have intermediate results, `--start` chooses where to start.

| `--start` | Starts at | Required saved results | GPU |
|---|---|---|---|
| `full` (default) | Inference on the test images | Trained weights and the downstream training data built on b12 | Yes |
| `cached` | Curve-level ensemble | The above, plus the 18 original and flipped predictions, the 6 last-window predictions and the section-break predictions | Yes |
| `post` | Segment relinking | The above, plus the candidate table, the selected curves and the estimated gain of each segment | No |
| `write` | Splitting and writing | The 6 main predictions, the final corrected curves and the split positions | No |

If inference stops partway, pass the previous work directory as `--assets` and a new directory as `--work`, and start from a step whose inputs are complete.

```bash
python3 predict.py --assets work-predict --start post --check
python3 predict.py --assets work-predict --start post --work work-predict2
```

This command lists the paths each mode needs.

```bash
python3 -c 'import predict; print(*predict.inputs("full"), sep="\n")'
```

## Training pipeline

`train.py` runs the following steps in the same order and with the same settings as the original experiments. The detector settings are in [configs/training.json](configs/training.json) and match the original `args.json` files.

1. **Preprocessing.** Convert the ground-truth polylines to a horizontal position per row ([prep_targets.py](src/prep_targets.py)) and record the size and format of every image ([image_info.py](src/image_info.py)).
2. **First detectors.** Train ResNet34 and ConvNeXt-Tiny at width 1,024, then fine-tune them at width 1,536.
3. **Pseudo-labels.** Predict the test images with an ensemble of 4 models ([rescore.py](eda/rescore.py), [rescore_submit.py](src/rescore_submit.py)) and turn the predictions into pseudo-labels ([prep_pseudo.py](src/prep_pseudo.py)). Only the lineage of model B uses them in training.
4. **First downstream models.** Train the classifier for spurious horizontal jumps ([jump_model.py](eda/jump_model.py)), the candidate scorer ([cand2.py](eda/cand2.py), [scorer2_fit.py](eda/scorer2_fit.py)) and the base relinking model ([relink_data2.py](eda/relink_data2.py), [fit_relink.py](eda/fit_relink.py)) on predictions for b01–b12.
5. **Main and support detectors.** Train the 6 support models, the lineage of model A with tags ([embed_pilot.py](src/embed_pilot.py), then 3 fine-tuning stages), the lineage of model B, and the lineage of model C with a DINOv3 encoder ([dino_init.py](src/dino_init.py)). A and B are finally fine-tuned for 16,000 steps on all batches, including b12. For lack of time, C was not fine-tuned on all batches in the original experiments either.
6. **Section-break detector and count models.** Train the ResNet18 section-break detector ([brk.py](src/brk.py)) and two models that predict the number of curves at each pixel ([dense.py](src/dense.py)).
7. **Training data for the downstream corrections.** Run detectors that were not trained on b12 (earlier stages of A and B) on b12 and build the training data for the LightGBM models that correct candidate selection and relinking ([dense_stack.py](eda/dense_stack.py), [seg_dense.py](src/seg_dense.py), [seg_tag.py](src/seg_tag.py)). These LightGBM models themselves are trained at inference time.

### Wells excluded from training

**Why exclude wells.** In some training wells the ground-truth polylines are shifted horizontally from the curves in the image, or do not correspond to the drawn curves at all. Training on them teaches the model to place curves off the ink. During development I therefore predicted the training data with the model of the time, treated wells whose ground truth barely matched the predictions as having wrong annotations, and excluded them from training.

**Three lists.** The lists were made at different times with different criteria, and different models use different lists. Each is a CSV with one well ID per row in the `id` column, stored in [configs/](configs/).

| File | Excluded wells | Count |
|---|---|---:|
| `exclude_mismatch.csv` | An early list: wells in b01–b11 where no prediction matched half or more of the ground-truth curves | 125 |
| `exclude_shift.csv` | A later list: wells in b01–b11 whose average window score was below 0.35 | 71 |
| `exclude_all.csv` | The 71 wells of `exclude_shift.csv` plus 7 wells from b12 chosen by the same criterion | 78 |

`exclude_mismatch.csv` and `exclude_shift.csv` use different criteria and share 62 wells.

**Where the final submission uses them.** All three lists were used to train models that the final submission depends on. Wells are excluded only in the stages listed below; earlier stages train on all wells.

| List | Training stages | Role in the final submission |
|---|---|---|
| `exclude_all.csv` | `pa_all`, `w2048_all` (the last 16,000 steps, including b12) | Main models A and B |
| `exclude_shift.csv` | `dino_tiny` → `dino_w2048` | Main model C |
| | `e6_wide` → `e14_taglong` | Tag features used in relinking |
| | `dense1`, `dense2` ([dense.py](src/dense.py)) | Count models that correct candidate selection and relinking |
| `exclude_mismatch.csv` | `cnxt_clean_ft` | One of the 6 support models that supply replacement candidates for relinking |

**Usage.** `train.py` reads the three files in `--exclude-dir` (default `configs/`). By default it excludes the same wells as the final submission. If you remove all three files, no well is excluded (the training data then differs slightly from the final submission). If only some of the files are present, it stops with an error.

`train.py` does not recompute the development-time predictions used to choose the excluded wells; only the resulting ID lists are included. The score column of the original lists was removed, because it was computed from the ground truth.

### Differences from the original experiments

- The section-break detector originally took its random seed from the clock. Here it is fixed with `--seed 0`.
- The two stages that were stopped early (`cnxt_proto_mix` at 20,000 steps, `dino_tiny` at 80,000 steps) are stopped with `stop_at`, without changing their learning-rate schedules.
- Because of differences in GPU operation order and parallelism, the trained weights do not exactly match the original ones.

## Inference pipeline

1. **Detect curves.** [cache_test.py](src/cache_test.py) processes each image in windows 1,600 pixels high. In each window, each of the 40 queries owns at most one curve and predicts its horizontal position in every row. Both the original and the horizontally flipped image are used.
2. **Combine candidates.** [cand2.py](eda/cand2.py) matches the same curve across the 6 predictions of the 3 main models and chooses a representative shape. The 12 predictions of the 6 support models are used during relinking to check whether other models support a curve.
3. **Select curves.** [choose.py](src/choose.py) scores the candidates. [dense.py](src/dense.py) collects pixel features along each curve, and [dense_apply.py](eda/dense_apply.py) revises the selection.
4. **Relink segments.** [seg_dense.py](src/seg_dense.py) and [seg_tag.py](src/seg_tag.py) compare the features of the current curve and a replacement. [seg_apply.py](eda/seg_apply.py) estimates the gain from the replacement, and [submit_trace.py](src/submit_trace.py) replaces the segments.
5. **Fix section breaks and the last window.** [brk_cuts2.py](eda/brk_cuts2.py) chooses split positions from the predictions of [brk.py](src/brk.py). When 200 rows or fewer remain in the last window, [cache_tail.py](src/cache_tail.py) re-runs inference on a window aligned to the bottom of the image, and [tail_fix2.py](eda/tail_fix2.py) merges the result.
6. **Write the coordinates.** [hedge.py](eda/hedge.py) moves each curve toward the midpoint of the predictions within 6 pixels. Finally the curves are split, the points are simplified, and the coordinate sequences of each well are saved as CSV.

## Checking the output

The submission ZIP contains a single file, `submission.csv`. In each row, `id` is the well ID and `curves` is JSON holding one coordinate sequence per curve. Each point is `[x, y]` with the origin at the top-left corner of the original image, and gaps within a curve are `null`.

```bash
python3 verify.py work-train/inference/subs/test_x6dstb_full/submission.csv.zip --sample data/sample_submission.csv
```

It checks the file name inside the ZIP, the CSV columns, duplicate, misordered, missing or extra IDs, and empty `curves`, and compares the SHA-256 of the extracted CSV with the original submission. With the same weights as the original submission, the output is as follows. With `--exact`, it exits with an error if the hash does not match.

```text
1000 wells, SHA-256 50af9484fa7a6743e44a84eb64c181103d35e10b4949ba6113f036a51b069665, reference match=True
```

Retrained models have different weights, so the hash will not match. This check covers the format only and does not compute Curve-PQ.

### What has been verified

| Check | Result |
|---|---|
| All steps from training to inference with the smoke profile (`--profile smoke`) | All 71 steps finished on an RTX 5080 on December 26, 2026 (about 1 h 36 min). The submission for the 3 test wells passed the format check |
| Outputs of the newly written scripts compared with the files of the original experiments | `image_info.py`, `dino_init.py` and `fit_relink.py` match the original files |
| Inference on one well with the original weights | The 18 predictions, the 6 last-window predictions and the pixel and tag features of segments match the original results |
| Writing all 1,000 wells from the original final corrected curves | The SHA-256 matches the original submission CSV |

The unit tests use neither the competition data nor a GPU.

```bash
python3 -m unittest discover -s tests -v
```

## Troubleshooting

| Message | What to check |
|---|---|
| `Missing competition files` | Check that the competition files are extracted under their original names in `data/` (or the directory given by `--data`). |
| `403` or `401` (kaggle command) | Check that you accepted the rules on the data page and that `~/.kaggle/kaggle.json` is correct. |
| `Missing inputs` (predict.py) | Check that `--assets` points to the work directory of a finished training run. |
| `The work directory exists` | Use a new `--work`, or add `--resume` with the same settings. |
| `Missing in <folder>: exclude_…` (exclusion lists) | Put all three `exclude_*.csv` files in `--exclude-dir`, or remove all of them. |
| `CUDA out of memory` | Check the memory used by other processes with `nvidia-smi`, then resume with `--resume` once it is free. |
| Pretrained weights cannot be downloaded | Check your internet connection and that the Hugging Face Hub is reachable. |
| `cc` not found | Install a C compiler and make sure `cc --version` works. |

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). The competition data, including the code provided with it, is governed by the competition rules, and the pretrained weights (ImageNet, DINOv3) by the licenses of their providers. Neither is included in this repository, and neither is covered by the Apache License 2.0.

## Citation

Igor Kuvaev and Dmitrii Rudenko. [ROGII 2: Wellbore Curve Tracing](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing). Kaggle, 2026.

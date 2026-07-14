# Shot Boundary Detection: PySceneDetect vs. TransNetV2 vs. AutoShot

Reproducible three-tier benchmark of shot-boundary detection:

| Tier | Tool | What it represents |
|---|---|---|
| Classical | PySceneDetect | Pixel-difference heuristic (fast, CPU, no ML) |
| Learned SOTA (2020) | TransNetV2 | CNN trained on shot boundaries |
| NAS SOTA (2023) | AutoShot | Architecture search on the TransNetV2 backbone |

## Setup

Requires Python ≥3.10 and `ffmpeg` on your PATH.

```bash
# 1. Create an environment
python3 -m venv .venv && source .venv/bin/activate

# 2. Install shared deps + PySceneDetect + TransNetV2 (PyTorch port, from PyPI)
pip install -r requirements.txt

# 3. Fetch AutoShot (research code + weights — no pip package)
bash setup_autoshot.sh
# clones github.com/wentaozhu/AutoShot into external/AutoShot and guides the
# ckpt_0_200_0.pth download (Google Drive / Baidu). See the script for links.
```

> `ffmpeg` install: macOS `brew install ffmpeg` · Ubuntu `sudo apt install ffmpeg`.
> GPU is optional but ~10–50x faster for TransNetV2/AutoShot (Day 5 measures this).

## Verify the install

```bash
python -c "from scenedetect import open_video; print('pyscenedetect ok')"
python -c "from transnetv2_pytorch import TransNetV2; print('transnetv2 ok')"
python -c "import os; print('autoshot repo ok' if os.path.isdir('external/AutoShot') else 'run setup_autoshot.sh')"
ffmpeg -version | head -1
```

## Run detection (Day 1+)

```bash
# All three tools, one clip -> results/<clip>.<tool>.json
python harness.py clips/news_hardcuts.mp4 --tool all

# Just AutoShot (uses external/AutoShot + ckpt_0_200_0.pth by default)
python harness.py clips/dissolves.mp4 --tool autoshot --autoshot-threshold 0.296

# Just PySceneDetect with a custom threshold (Day 3 threshold sweep)
python harness.py clips/flashes.mp4 --tool pyscenedetect --threshold 20
```

`--tool both` = pyscenedetect + transnetv2; `--tool all` adds autoshot.
Each tool writes an identical JSON schema, so a missing/failed tool never blocks the others.

## Score against ground truth (Day 4)

Put hand/dataset labels in `results/gt/<clip>.gt.json`:

```json
{
  "video": "news_hardcuts.mp4",
  "boundaries": [
    {"frame": 120, "type": "cut"},
    {"frame": 340, "type": "gradual"}
  ]
}
```

Then:

```bash
python metrics.py --tool pyscenedetect --tolerance 5 --by-type
python metrics.py --tool transnetv2   --tolerance 5 --by-type
python metrics.py --tool autoshot     --tolerance 5 --by-type
```

`--by-type` prints overall, cut-only, and gradual-only P/R/F1 — the core comparison table.
`metrics.py` keys off the tool name in each filename, so AutoShot is scored with no code change.

## Layout

```
harness.py            # video -> boundary-list wrapper (3 tools, one JSON schema)
metrics.py            # P/R/F1 with ±frame tolerance, split by transition type
compare.py            # cross-tool agreement (for clips without ground truth)
label_sintel.py       # helper for hand-labeling ground truth
setup_autoshot.sh     # clone AutoShot + guide the weights download
fetch_sintel.sh       # download the Sintel trailer test clip
requirements.txt
scene_pipeline/       # CPU-only layered detector (base + twin-comparison + router)
clips/                # your test videos (create this)
results/              # per-clip predictions (auto-created)
results/gt/           # ground-truth labels (you provide)
external/AutoShot/    # cloned AutoShot repo + ckpt_0_200_0.pth
```

## AutoShot notes

- **Not on PyPI.** The model class is imported from the cloned repo
  (`supernet_flattransf_3_8_8_8_13_12_0_16_60.py`); weights come from the authors'
  Google Drive / Baidu. `setup_autoshot.sh` handles the clone and points you at both.
- **Operating point 0.296.** That is the paper's best-F1 threshold, not 0.5. The
  harness defaults `--autoshot-threshold` to it; TransNetV2 keeps its own 0.5.
- **Sanity check before trusting numbers.** AutoShot inherits TransNetV2's backbone,
  so on clean hard cuts the two should nearly agree. A large divergence there means
  a preprocessing bug in the adapter, not a real model difference.

## Datasets for Day 4

TransNetV2/AutoShot are commonly benchmarked on ClipShots, BBC Planet Earth, and RAI;
AutoShot also ships the short-form **SHOT** dataset (Google Drive / Baidu, see the
[AutoShot repo](https://github.com/wentaozhu/AutoShot)). Its headline +4.2% F1 over
TransNetV2 is measured on SHOT (short-form video) — cite the ClipShots/BBC/RAI numbers
(~1%) if your content is long-form/broadcast.

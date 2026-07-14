# shot-boundary-harness

Reproducible harness for comparing three shot-boundary detectors on the same video:

| Tier | Tool | What it represents |
|---|---|---|
| Classical | [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) | Pixel-difference heuristic (fast, CPU, no ML) |
| Learned (2020) | [TransNetV2](https://github.com/soCzech/TransNetV2) | CNN trained on shot boundaries |
| NAS (2023) | [AutoShot](https://github.com/wentaozhu/AutoShot) | Architecture search on the TransNetV2 backbone |

One command runs all three; every tool writes the same JSON schema so results are directly comparable.

## Quick start

Requires Python ≥3.10 and `ffmpeg` on your PATH.

```bash
git clone https://github.com/ravi-movva/shot-boundary-harness.git
cd shot-boundary-harness

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash fetch_sintel.sh          # download test clips into data/
bash setup_autoshot.sh        # clone AutoShot + download weights

python harness.py data/sintel_trailer-1080p.mp4 --tool all
python metrics.py --tool transnetv2 --tolerance 5 --by-type
```

> `ffmpeg`: macOS `brew install ffmpeg` · Ubuntu `sudo apt install ffmpeg`  
> GPU is optional but ~10–50× faster for TransNetV2/AutoShot.

## Verify the install

```bash
python -c "from scenedetect import open_video; print('pyscenedetect ok')"
python -c "from transnetv2_pytorch import TransNetV2; print('transnetv2 ok')"
python -c "import os; print('autoshot repo ok' if os.path.isdir('external/AutoShot') else 'run setup_autoshot.sh')"
ffmpeg -version | head -1
```

## Run detection

```bash
# All three tools -> results/<clip>.<tool>.json
python harness.py data/sintel_trailer-1080p.mp4 --tool all

# Single tool
python harness.py data/sintel_trailer-1080p.mp4 --tool pyscenedetect --threshold 27
python harness.py data/sintel_trailer-1080p.mp4 --tool autoshot --autoshot-threshold 0.296
```

`--tool both` = pyscenedetect + transnetv2; `--tool all` adds autoshot.
Each tool writes an identical JSON schema, so a missing/failed tool never blocks the others.

## Score against ground truth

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

## Reference results (Sintel trailer)

Hand-labeled ground truth: `results/gt/sintel_trailer-1080p.gt.json` (14 boundaries, ±5-frame tolerance).

| Tool | Overall F1 | Hard cuts | Gradual |
|---|---|---|---|
| PySceneDetect | 0.52 | 6/6 | 0/8 |
| TransNetV2 | 0.96 | 6/6 | 7/8 |
| AutoShot | 0.75 | 5/6 | 7/8 |

Reproduce with `python metrics.py --tool <name> --tolerance 5 --by-type`.

## Layout

```
harness.py            # video -> boundary-list wrapper (3 tools, one JSON schema)
metrics.py            # P/R/F1 with ±frame tolerance, split by transition type
compare.py            # cross-tool agreement (for clips without ground truth)
label_sintel.py       # helper for hand-labeling ground truth
setup_autoshot.sh     # clone AutoShot + guide the weights download
fetch_sintel.sh       # download the Sintel trailer test clip
requirements.txt
scene_pipeline/       # optional CPU-only layered detector (base + twin-comparison)
data/                 # test videos (fetch_sintel.sh)
clips/                # your own test videos
results/              # per-clip predictions
results/gt/           # ground-truth labels
external/AutoShot/    # cloned via setup_autoshot.sh (not in git)
```

## scene_pipeline (optional)

A CPU-only, ML-free layered detector for hard cuts + fades + cross-dissolves.
See `scene_pipeline/pipeline.py` and `scene_pipeline/benchmark.py`.

## AutoShot notes

- **Not on PyPI.** The model class is imported from the cloned repo
  (`supernet_flattransf_3_8_8_8_13_12_0_16_60.py`); weights come from the authors'
  Google Drive / Baidu. `setup_autoshot.sh` handles the clone and points you at both.
- **Operating point 0.296.** That is the paper's best-F1 threshold, not 0.5. The
  harness defaults `--autoshot-threshold` to it; TransNetV2 keeps its own 0.5.
- **Sanity check before trusting numbers.** AutoShot inherits TransNetV2's backbone,
  so on clean hard cuts the two should nearly agree. A large divergence there means
  a preprocessing bug in the adapter, not a real model difference.

## License

MIT — see [LICENSE](LICENSE).

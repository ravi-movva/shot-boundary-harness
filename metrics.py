"""
Scoring for shot-boundary detection with a frame-tolerance window.

A predicted boundary counts as a true positive if it falls within +/- tolerance
frames of an unmatched ground-truth boundary (greedy nearest matching, each GT used once).

Ground truth format (results/gt/<video_stem>.gt.json):
    {
      "video": "clip.mp4",
      "boundaries": [ {"frame": 120, "type": "cut"},
                      {"frame": 340, "type": "gradual"}, ... ]
    }

Prediction files come from harness.py: results/<video_stem>.<tool>.json

Usage:
    python metrics.py --tool pyscenedetect --tolerance 5
    python metrics.py --tool transnetv2 --tolerance 5 --by-type
"""
import argparse
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
GT_DIR = RESULTS_DIR / "gt"


def match(preds, gts, tolerance):
    """Greedy match. Returns (tp, fp, fn, matched_gt_indices)."""
    pred_frames = sorted(p["frame"] for p in preds)
    gt_frames = sorted(g["frame"] for g in gts)
    used = [False] * len(gt_frames)
    tp = 0
    matched_idx = []
    for pf in pred_frames:
        best, best_d = -1, tolerance + 1
        for i, gf in enumerate(gt_frames):
            if used[i]:
                continue
            d = abs(pf - gf)
            if d <= tolerance and d < best_d:
                best, best_d = i, d
        if best >= 0:
            used[best] = True
            tp += 1
            matched_idx.append(best)
    fp = len(pred_frames) - tp
    fn = used.count(False)
    return tp, fp, fn, matched_idx


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def score_video(stem, tool, tolerance, gt_type=None):
    pred_path = RESULTS_DIR / f"{stem}.{tool}.json"
    gt_path = GT_DIR / f"{stem}.gt.json"
    if not (pred_path.exists() and gt_path.exists()):
        return None
    preds = json.loads(pred_path.read_text())["boundaries"]
    gts = json.loads(gt_path.read_text())["boundaries"]
    if gt_type:  # e.g. only score "gradual" transitions
        gts = [g for g in gts if g.get("type") == gt_type]
    return match(preds, gts, tolerance)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", required=True)
    ap.add_argument("--tolerance", type=int, default=5)
    ap.add_argument("--by-type", action="store_true",
                    help="also report gradual-only and cut-only F1")
    a = ap.parse_args()

    stems = sorted({p.name.split(f".{a.tool}.json")[0]
                    for p in RESULTS_DIR.glob(f"*.{a.tool}.json")})
    if not stems:
        print(f"No prediction files for tool '{a.tool}' in {RESULTS_DIR}")
        return

    buckets = {"overall": None}
    if a.by_type:
        buckets.update({"cut": None, "gradual": None})

    for bucket in buckets:
        gt_type = None if bucket == "overall" else bucket
        TP = FP = FN = 0
        for stem in stems:
            res = score_video(stem, a.tool, a.tolerance, gt_type)
            if res:
                tp, fp, fn, _ = res
                TP += tp; FP += fp; FN += fn
        p, r, f = prf(TP, FP, FN)
        print(f"[{a.tool}] {bucket:8s}  P={p:.3f}  R={r:.3f}  F1={f:.3f}  "
              f"(TP={TP} FP={FP} FN={FN}, tol=±{a.tolerance})")


if __name__ == "__main__":
    main()

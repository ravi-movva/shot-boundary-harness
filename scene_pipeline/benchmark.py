"""
benchmark.py  --  measure four configurations against the ground-truth clip.

  A. ContentDetector(27)                     -- hard cuts only
  B. ContentDetector(12)  [lowered]          -- the "jumpier detector" trap
  C. ContentDetector(27) + ThresholdDetector -- the always-on base
  D. Base + twin-comparison                  -- best of both (ML-free)

Reports per-transition-type recall and overall precision, writes results.json,
and renders the measured content signal (signal.pdf / signal.png).
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scenedetect import open_video, SceneManager, StatsManager
from scenedetect.detectors import ContentDetector, ThresholdDetector
from base_detector import run_base
from twin_comparison import find_dissolves

CUT_TOL = 8    # a hard-cut detection must land within +/- this many frames
SPAN_PAD = 3   # a gradual-transition detection must land inside the span (+/- pad)
GT = json.load(open("ground_truth.json"))
EVENTS = GT["events"]


def content_only(threshold):
    stats = StatsManager()
    mgr = SceneManager(stats_manager=stats)
    mgr.add_detector(ContentDetector(threshold=threshold))
    mgr.detect_scenes(open_video("clip.mp4"), show_progress=False)
    return [s[0].frame_num for s in mgr.get_scene_list() if s[0].frame_num != 0]


def naive_threshold(content_val, theta, min_gap=15):
    """A transparent per-frame threshold: flag every frame with d(n) > theta,
    then merge flags within min_gap into a single boundary. This is the pure
    'just lower the number' baseline, without any detector-specific filtering."""
    fired = [f for f in sorted(content_val) if content_val[f] > theta]
    merged, last = [], -10 ** 9
    for f in fired:
        if f - last > min_gap:
            merged.append(f)
        last = f
    return merged


def gt_window(ev):
    if ev["type"] == "cut":
        return ev["frame"] - CUT_TOL, ev["frame"] + CUT_TOL
    return ev["start"] - SPAN_PAD, ev["end"] + SPAN_PAD


def evaluate(detected_frames):
    """Return per-type recall counts and precision."""
    detected = sorted(detected_frames)
    matched_det = set()
    per_type = {"cut": [0, 0], "dissolve": [0, 0], "fade": [0, 0]}  # [hit, total]
    for ev in EVENTS:
        lo, hi = gt_window(ev)
        per_type[ev["type"]][1] += 1
        hit = False
        for d in detected:
            if lo <= d <= hi:
                hit = True
                matched_det.add(d)
        per_type[ev["type"]][0] += int(hit)
    tp = len(matched_det)
    fp = len([d for d in detected if d not in matched_det])
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    return per_type, precision, len(detected), fp


def recall(pt, t):
    hit, tot = pt[t]
    return hit / tot if tot else 0.0


# ---- main configs ----
base_ev, content_val = run_base("clip.mp4")
configs = {
    "A. Content(27)": content_only(27),
    "B. Content(27) + Threshold  [base]": [e["frame"] for e in base_ev],
    "C. Base + twin-comparison  [ML-free]":
        [e["frame"] for e in base_ev] + [d["frame"] for d in find_dissolves(content_val)],
}

rows = []
hdr = f"{'configuration':38s} {'cuts':>6s} {'diss':>6s} {'fade':>6s} {'prec':>6s} {'#det':>5s} {'FP':>4s}"
print(hdr); print("-" * len(hdr))
for name, det in configs.items():
    pt, prec, ndet, fp = evaluate(det)
    print(f"{name:38s} {recall(pt,'cut'):>5.0%} {recall(pt,'dissolve'):>6.0%} "
          f"{recall(pt,'fade'):>6.0%} {prec:>6.0%} {ndet:>5d} {fp:>4d}")
    rows.append({"config": name, "cut_recall": recall(pt, "cut"),
                 "dissolve_recall": recall(pt, "dissolve"),
                 "fade_recall": recall(pt, "fade"), "precision": prec,
                 "n_detected": ndet, "false_positives": fp})

# ---- the "jumpier detector" trap: a per-frame threshold sweep ----
print("\nPer-frame threshold sweep (no accumulation) -- the trap:")
print(f"{'theta':>6s} {'diss recall':>12s} {'false positives':>16s}")
sweep = []
for theta in [27, 12, 8, 6, 5]:
    det = naive_threshold(content_val, theta)
    pt, prec, ndet, fp = evaluate(det)
    print(f"{theta:>6d} {recall(pt,'dissolve'):>11.0%} {fp:>16d}")
    sweep.append({"theta": theta, "dissolve_recall": recall(pt, "dissolve"),
                  "false_positives": fp})

json.dump({"configs": rows, "threshold_sweep": sweep},
          open("results.json", "w"), indent=2)

# ---- figure: the measured content signal ----
frames = sorted(content_val)
vals = [content_val[f] for f in frames]

fig, ax = plt.subplots(figsize=(9.2, 3.6))
ax.plot(frames, vals, color="#1c1c1c", lw=1.0, zorder=5)

# ground-truth spans / marks
for ev in EVENTS:
    if ev["type"] == "dissolve":
        ax.axvspan(ev["start"], ev["end"], color="#2f6d8c", alpha=0.14, zorder=1)
    elif ev["type"] == "fade":
        ax.axvspan(ev["start"], ev["end"], color="#777777", alpha=0.16, zorder=1)
    else:  # cut
        ax.axvline(ev["frame"], color="#9b1c1c", ls=":", lw=1.0, alpha=0.6, zorder=2)

# thresholds
ax.axhline(27, color="#9b1c1c", lw=1.4, ls="--", zorder=4)
ax.axhline(2.5, color="#2f6d8c", lw=1.1, ls="--", zorder=4)
ax.text(505, 27, r" $\tau_{\rm cut}=27$", color="#9b1c1c", va="center", fontsize=9)
ax.text(505, 2.5, r" $T_s=2.5$", color="#2f6d8c", va="center", fontsize=9)

# labels for one of each transition type
ax.annotate("hard cut\n(one-frame spike)", xy=(48, 55), xytext=(70, 48),
            fontsize=8.5, color="#9b1c1c",
            arrowprops=dict(arrowstyle="->", color="#9b1c1c", lw=0.8))
ax.annotate("dissolve\n(sustained plateau,\nunder the cut line)", xy=(111, 5),
            xytext=(120, 20), fontsize=8.5, color="#2f6d8c",
            arrowprops=dict(arrowstyle="->", color="#2f6d8c", lw=0.8))
ax.annotate("fade to black", xy=(326, 35), xytext=(345, 44), fontsize=8.5,
            color="#555555", arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8))

ax.set_xlim(0, 560)
ax.set_ylim(0, 60)
ax.set_xlabel("frame number")
ax.set_ylabel(r"content difference  $d(n)$")
ax.set_title("Measured per-frame content signal  (synthetic clip, 504 frames)",
             fontsize=10)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig("signal.pdf")
fig.savefig("signal.png", dpi=140)
print("\nwrote results.json, signal.pdf, signal.png")

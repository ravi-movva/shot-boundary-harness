"""
Generate a synthetic test clip with KNOWN ground-truth boundaries.

Timeline (24 fps, 320x180). Transition types:
  - hard cut   : instantaneous shot change
  - dissolve   : 30-frame linear cross-fade between two shots (both fully lit)
  - fade        : 30-frame fade to black

Each shot has mild intra-shot motion (a drifting bright bar) so that the
per-frame difference signal is non-zero WITHIN a shot -- this is what makes
the "just lower the threshold" approach flood with false positives.
"""
import cv2
import numpy as np
import json
import os

RNG = np.random.default_rng(7)
W, H, FPS = 320, 180, 24
HERE = os.path.dirname(os.path.abspath(__file__))


def make_shot_base(seed):
    """A distinct, photograph-like still: low-freq colour field + texture."""
    r = np.random.default_rng(seed)
    small = r.integers(0, 255, size=(6, 10, 3), dtype=np.uint8)
    base = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    # dominant hue tint so shots are clearly different
    tint = r.integers(30, 220, size=3).astype(np.float32)
    base = 0.55 * base + 0.45 * tint
    # fine texture
    base += r.normal(0, 6, size=(H, W, 3))
    return np.clip(base, 0, 255)


def render_frame(base, t, bursts=()):
    """
    Mostly-static shot (calm background) with occasional MOTION BURSTS: a fast
    object crosses for a few frames, producing brief high spikes in the content
    signal -- the kind of ordinary motion that fools a lowered threshold but that
    twin-comparison rejects because it doesn't sustain.
    """
    f = base.copy()
    for (b0, b1) in bursts:
        if b0 <= t <= b1:
            r = np.random.default_rng(9000 + t)          # jumpy position -> big diff
            cx, cy = int(r.integers(0, W)), int(r.integers(0, H))
            cv2.circle(f, (cx, cy), 26, (255, 255, 255), -1)
            cv2.circle(f, (W - cx, cy), 20, (10, 10, 10), -1)
    f = f + np.random.default_rng(1000 + t).normal(0, 1.2, size=f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


# a few short, well-separated motion bursts within every shot
def shot_bursts():
    return [(8, 11), (24, 27), (38, 40)]


# ---- build timeline as a list of segments ----
SHOT_LEN = 48
DIS = 30   # dissolve length
FADE = 30

shots = [make_shot_base(s) for s in range(8)]

frames = []          # list of HxWx3 uint8
events = []          # ground truth: {type, frame or span}
gt_frame = 0


def emit_shot(idx):
    global gt_frame
    for t in range(SHOT_LEN):
        frames.append(render_frame(shots[idx], t, bursts=shot_bursts()))
        gt_frame += 1


def emit_dissolve(a, b):
    """Linear cross-fade from last look of shot a to first look of shot b."""
    global gt_frame
    fa = render_frame(shots[a], SHOT_LEN)   # frozen end of A
    fb = render_frame(shots[b], 0)          # frozen start of B
    start = gt_frame
    for k in range(DIS):
        alpha = (k + 1) / (DIS + 1)
        blend = ((1 - alpha) * fa + alpha * fb).astype(np.uint8)
        frames.append(blend)
        gt_frame += 1
    events.append({"type": "dissolve", "start": start, "end": gt_frame - 1})


def emit_fade(a):
    global gt_frame
    fa = render_frame(shots[a], SHOT_LEN)
    start = gt_frame
    for k in range(FADE):
        alpha = 1 - (k + 1) / FADE
        frames.append((alpha * fa).astype(np.uint8))
        gt_frame += 1
    events.append({"type": "fade", "start": start, "end": gt_frame - 1})


# Sequence: shot | transition | shot ...
emit_shot(0)
events.append({"type": "cut", "frame": gt_frame}); emit_shot(1)   # hard cut
emit_dissolve(1, 2); emit_shot(2)                                  # dissolve
events.append({"type": "cut", "frame": gt_frame}); emit_shot(3)   # hard cut
emit_dissolve(3, 4); emit_shot(4)                                 # dissolve
emit_fade(4); emit_shot(5)                                        # fade to black
events.append({"type": "cut", "frame": gt_frame}); emit_shot(6)   # hard cut
emit_dissolve(6, 7); emit_shot(7)                                 # dissolve

# ---- write video ----
out_path = os.path.join(HERE, "clip.mp4")
vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for f in frames:
    vw.write(f)
vw.release()

gt = {"fps": FPS, "width": W, "height": H, "n_frames": len(frames), "events": events}
with open(os.path.join(HERE, "ground_truth.json"), "w") as fh:
    json.dump(gt, fh, indent=2)

n_cut = sum(e["type"] == "cut" for e in events)
n_dis = sum(e["type"] == "dissolve" for e in events)
n_fade = sum(e["type"] == "fade" for e in events)
print(f"wrote {out_path}  ({len(frames)} frames, {len(frames)/FPS:.1f}s)")
print(f"ground truth: {n_cut} hard cuts, {n_dis} dissolves, {n_fade} fade")
for e in events:
    print("  ", e)

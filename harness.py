"""
Unified shot-boundary harness: video in -> list of boundary frames out.
Same output format for PySceneDetect and TransNetV2 so results are directly comparable.

Usage:
    python harness.py path/to/video.mp4 --tool pyscenedetect --threshold 27 [--backend pyav]
    python harness.py path/to/video.mp4 --tool transnetv2 --device cpu [--weights path/to/weights.pth]
    python harness.py path/to/video.mp4 --tool autoshot --autoshot-repo external/AutoShot
    python harness.py path/to/video.mp4 --tool all       # pyscenedetect + transnetv2 + autoshot

Output: results/<video_stem>.<tool>.json
    {
      "video": "clip.mp4",
      "tool": "pyscenedetect",
      "params": {...},
      "fps": 25.0,
      "boundaries": [ {"frame": 120, "type": "cut", "score": null}, ... ],
      "runtime_sec": 3.4
    }
"""
import argparse
import json
import time
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# PySceneDetect adapter
# ---------------------------------------------------------------------------
def run_pyscenedetect(video_path, threshold=27.0, min_scene_len=15, backend="opencv"):
    """Content-based (HSV pixel-difference) detection. Good on hard cuts.

    `backend` selects the decode path: "opencv" (default) or "pyav" (requires the
    `av` package). PyAV gives more reliable frame/timestamp handling on
    variable-frame-rate or exotic-codec inputs; on constant-fps clips both match.
    """
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector

    video = open_video(str(video_path), backend=backend)
    fps = video.frame_rate
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=threshold, min_scene_len=min_scene_len))
    sm.detect_scenes(video)

    scene_list = sm.get_scene_list()
    # A scene boundary = start frame of every scene after the first.
    boundaries = []
    for start, _end in scene_list[1:]:
        boundaries.append({"frame": start.get_frames(), "type": "cut", "score": None})

    return {
        "fps": float(fps),
        "boundaries": boundaries,
        "params": {"threshold": threshold, "min_scene_len": min_scene_len, "backend": backend},
    }


# ---------------------------------------------------------------------------
# TransNetV2 adapter
# ---------------------------------------------------------------------------
def run_transnetv2(video_path, weights=None, prob_threshold=0.5, device="auto"):
    """Learned CNN shot-boundary detector. Handles gradual transitions.

    Uses the `transnetv2-pytorch` package (PyTorch runtime). Its mid-level
    predict_video / predictions_to_scenes API matches the original TF version.
    `weights` optionally points at a transnetv2-pytorch-weights.pth state_dict;
    if omitted, the model uses whatever weights the package ships/auto-loads.
    """
    import torch
    from transnetv2_pytorch import TransNetV2

    model = TransNetV2(device=device)
    model.eval()
    if weights:
        state_dict = torch.load(str(weights), map_location=model.device)
        model.load_state_dict(state_dict)

    with torch.no_grad():
        _video_frames, single_frame_pred, _all_frame_pred = model.predict_video(str(video_path))
    # predict_video returns a torch.Tensor; predictions_to_scenes needs a numpy array.
    single_frame_pred = single_frame_pred.cpu().numpy()
    scenes = model.predictions_to_scenes(single_frame_pred, threshold=prob_threshold)

    # scenes is Nx2 array of [start_frame, end_frame]; boundary = start of each scene after first.
    boundaries = []
    for row in scenes[1:]:
        f = int(row[0])
        boundaries.append({"frame": f, "type": "boundary", "score": float(single_frame_pred[f])})

    # fps via opencv (TransNetV2 resamples internally; keep source fps for scoring)
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    return {
        "fps": float(fps),
        "boundaries": boundaries,
        "params": {"prob_threshold": prob_threshold, "weights": str(weights), "device": device},
    }


# ---------------------------------------------------------------------------
# AutoShot adapter
# ---------------------------------------------------------------------------
# AutoShot (CVPR-NAS 2023) is a NAS-derived successor to TransNetV2: same 48x27
# input pipeline and same predictions->scenes convention, but a searched
# backbone with added self-attention. It ships as research code (no pip pkg),
# so we clone the repo, import its supernet class, and reproduce the exact
# inference recipe from the authors' eval script (compare_inference_*.py + utils.py):
#   - decode video to 48x27 rgb24 via ffmpeg
#   - pad + slide 100-frame windows, stride 50
#   - forward as channel-first [B, C, T, H, W], sigmoid, keep middle 50 frames
#   - default operating threshold 0.296 (the paper's best-F1 point, NOT 0.5)
def _predictions_to_scenes(predictions):
    """Collapse a per-frame 0/1 boundary vector into [start, end] scenes.
    Identical logic to AutoShot/TransNetV2 utils.predictions_to_scenes."""
    import numpy as np
    scenes, t, t_prev, start = [], -1, 0, 0
    for i, t in enumerate(predictions):
        if t_prev == 1 and t == 0:
            start = i
        if t_prev == 0 and t == 1 and i != 0:
            scenes.append([start, i])
        t_prev = t
    if t == 0:
        scenes.append([start, i])
    if len(scenes) == 0:
        return np.array([[0, len(predictions) - 1]], dtype=np.int32)
    return np.array(scenes, dtype=np.int32)


def run_autoshot(video_path, autoshot_repo="external/AutoShot", weights=None,
                 prob_threshold=0.296, device="auto"):
    """Learned NAS shot-boundary detector (AutoShot). Handles gradual transitions.

    `autoshot_repo` must point at a clone of github.com/wentaozhu/AutoShot
    (provides the supernet module). `weights` defaults to `<repo>/ckpt_0_200_0.pth`
    downloaded from the authors' Google Drive / Baidu link (see setup_autoshot.sh).
    """
    import sys
    import numpy as np
    import torch
    import ffmpeg

    repo = Path(autoshot_repo)
    if not repo.is_absolute():
        repo = Path(__file__).parent / repo
    if not repo.exists():
        raise FileNotFoundError(
            f"AutoShot repo not found at {repo}. Run setup_autoshot.sh first.")
    sys.path.insert(0, str(repo))
    # The model class lives in a file with a long searched-architecture name.
    from supernet_flattransf_3_8_8_8_13_12_0_16_60 import TransNetV2Supernet

    if device == "auto":
        # NOTE: AutoShot's supernet uses fancy index buffers that don't move onto
        # MPS, so `auto` deliberately skips MPS here (CUDA or CPU only). The clip
        # is tiny (48x27), so CPU is plenty fast.
        device = "cuda" if torch.cuda.is_available() else "cpu"

    weights = Path(weights) if weights else repo / "ckpt_0_200_0.pth"
    if not weights.exists():
        raise FileNotFoundError(
            f"AutoShot weights not found at {weights}. "
            "Download ckpt_0_200_0.pth (see setup_autoshot.sh).")

    model = TransNetV2Supernet().eval()
    state = torch.load(str(weights), map_location=device)
    net = state["net"] if isinstance(state, dict) and "net" in state else state
    model_dict = model.state_dict()
    net = {k: v for k, v in net.items() if k in model_dict}
    model_dict.update(net)
    model.load_state_dict(model_dict)
    model = model.to(device)

    # --- decode to 48x27 rgb24 (AutoShot utils.get_frames) ---
    w, h = 48, 27
    raw, _ = (
        ffmpeg.input(str(video_path))
        .output("pipe:", format="rawvideo", pix_fmt="rgb24", s=f"{w}x{h}")
        .run(capture_stdout=True, capture_stderr=True)
    )
    frames = np.frombuffer(raw, np.uint8).reshape([-1, h, w, 3])
    n = len(frames)

    # --- pad + sliding 100-frame windows, stride 50 (AutoShot utils.get_batches) ---
    reminder = (50 - n % 50) % 50
    padded = np.concatenate([frames[:1]] * 25 + [frames] + [frames[-1:]] * (reminder + 25), 0)

    preds = []
    with torch.no_grad():
        for i in range(0, len(padded) - 50, 50):
            batch = padded[i:i + 100]
            # channel-first [1, C, T, H, W]; raw 0-255 floats, matching authors' predict()
            x = torch.from_numpy(batch.transpose((3, 0, 1, 2))[np.newaxis, ...]).float().to(device)
            out = model(x)
            if isinstance(out, tuple):
                out = out[0]
            p = torch.sigmoid(out[0]).detach().cpu().numpy()
            preds.append(p[25:75])  # keep only the central 50 frames of each window
    single = np.concatenate(preds, 0)[:n].reshape(-1)

    binary = (single > prob_threshold).astype(np.uint8)
    scenes = _predictions_to_scenes(binary)
    boundaries = []
    for row in scenes[1:]:
        f = int(row[0])
        boundaries.append({"frame": f, "type": "boundary", "score": float(single[f])})

    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    return {
        "fps": float(fps),
        "boundaries": boundaries,
        "params": {"prob_threshold": prob_threshold, "weights": str(weights),
                   "device": device, "autoshot_repo": str(repo)},
    }


# ---------------------------------------------------------------------------
def run(video_path, tool, **kwargs):
    video_path = Path(video_path)
    t0 = time.time()
    if tool == "pyscenedetect":
        out = run_pyscenedetect(video_path, **{k: v for k, v in kwargs.items()
                                               if k in ("threshold", "min_scene_len", "backend")})
    elif tool == "transnetv2":
        out = run_transnetv2(video_path, **{k: v for k, v in kwargs.items()
                                            if k in ("weights", "prob_threshold", "device")})
    elif tool == "autoshot":
        out = run_autoshot(
            video_path,
            autoshot_repo=kwargs.get("autoshot_repo", "external/AutoShot"),
            weights=kwargs.get("autoshot_weights"),
            prob_threshold=kwargs.get("autoshot_threshold", 0.296),
            device=kwargs.get("device", "auto"),
        )
    else:
        raise ValueError(f"unknown tool {tool}")
    out.update({
        "video": video_path.name,
        "tool": tool,
        "runtime_sec": round(time.time() - t0, 3),
    })
    dest = RESULTS_DIR / f"{video_path.stem}.{tool}.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"[{tool}] {len(out['boundaries'])} boundaries, "
          f"{out['runtime_sec']}s -> {dest}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--tool",
                    choices=["pyscenedetect", "transnetv2", "autoshot", "both", "all"],
                    default="all")
    ap.add_argument("--threshold", type=float, default=27.0)
    ap.add_argument("--min-scene-len", type=int, default=15, dest="min_scene_len")
    ap.add_argument("--weights", default=None, help="TransNetV2 weights (.pth)")
    ap.add_argument("--prob-threshold", type=float, default=0.5, dest="prob_threshold",
                    help="TransNetV2 boundary threshold")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    ap.add_argument("--backend", choices=["opencv", "pyav"], default="opencv",
                    help="PySceneDetect video decode backend")
    ap.add_argument("--autoshot-repo", default="external/AutoShot", dest="autoshot_repo",
                    help="path to a clone of github.com/wentaozhu/AutoShot")
    ap.add_argument("--autoshot-weights", default=None, dest="autoshot_weights",
                    help="AutoShot checkpoint (default <repo>/ckpt_0_200_0.pth)")
    ap.add_argument("--autoshot-threshold", type=float, default=0.296, dest="autoshot_threshold",
                    help="AutoShot boundary threshold (paper best-F1 = 0.296)")
    a = ap.parse_args()

    if a.tool == "both":
        tools = ["pyscenedetect", "transnetv2"]
    elif a.tool == "all":
        tools = ["pyscenedetect", "transnetv2", "autoshot"]
    else:
        tools = [a.tool]

    for t in tools:
        try:
            run(a.video, t, threshold=a.threshold, min_scene_len=a.min_scene_len,
                weights=a.weights, prob_threshold=a.prob_threshold, device=a.device,
                backend=a.backend, autoshot_repo=a.autoshot_repo,
                autoshot_weights=a.autoshot_weights, autoshot_threshold=a.autoshot_threshold)
        except Exception as e:
            print(f"[{t}] FAILED: {e}")


if __name__ == "__main__":
    main()

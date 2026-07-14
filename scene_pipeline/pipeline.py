"""
pipeline.py  --  orchestrator: best of both, one decode pass.

    base (always-on)  ->  ContentDetector(27) + ThresholdDetector   [cuts + fades]
    twin-comparison   ->  fills in cross-dissolves the base is blind to
    (optional) router ->  confirm plateaus with TransNetV2 if it is running

Twin/learned dissolves that overlap a boundary the base already found are dropped:
the base takes precedence, so a fade stays a fade and nothing is double-counted.
"""
from base_detector import run_base
from twin_comparison import find_dissolves
from router import find_candidate_windows, confirm_with_transnet


def detect(video_path, content_threshold=27.0, fade_threshold=12.0,
           Ts=2.5, Th=40.0, min_len=10, dedup_window=15,
           use_transnet=False, transnet_fn=None):
    events, content_val = run_base(video_path, content_threshold, fade_threshold)
    base_frames = [e["frame"] for e in events]

    def is_new(frame):
        return all(abs(frame - bf) > dedup_window for bf in base_frames)

    # ML-free dissolve recovery
    for d in find_dissolves(content_val, Ts=Ts, Th=Th, min_len=min_len,
                            hard_cut_level=content_threshold):
        if is_new(d["frame"]):
            events.append(d)

    # optional learned confirmation (only if you actually run TransNetV2)
    if use_transnet:
        windows = find_candidate_windows(content_val, Ts=Ts, min_len=min_len,
                                         hard_cut_level=content_threshold)
        for d in confirm_with_transnet(video_path, windows, transnet_fn):
            if is_new(d["frame"]):
                events.append(d)

    events.sort(key=lambda e: e["frame"])
    return events


if __name__ == "__main__":
    import sys
    for e in detect(sys.argv[1] if len(sys.argv) > 1 else "clip.mp4"):
        span = f"  span {e['start']}-{e['end']}" if "start" in e else ""
        print(f"frame {e['frame']:4d}  {e['type']:9s} [{e['src']}]{span}")

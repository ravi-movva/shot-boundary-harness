"""
base_detector.py  --  the always-on base layer.

ContentDetector (hard cuts) + ThresholdDetector (fades to black), combined in a
single SceneManager pass. This is the cheap, CPU-only, deterministic detector you
run on EVERY video. It is near-perfect on hard cuts and catches fades; it does not
see cross-dissolves (that gap is filled by twin_comparison.py).

Returns:
    events        : list of {"frame": int, "type": "cut"|"fade", "src": "base"}
    content_val   : dict {frame_number: float}  -- the per-frame content signal,
                    reused by the dissolve detector so the video is decoded once.
"""
from scenedetect import open_video, SceneManager, StatsManager
from scenedetect.detectors import ContentDetector, ThresholdDetector


def _boundaries(mgr):
    return [s[0].frame_num for s in mgr.get_scene_list() if s[0].frame_num != 0]


def run_base(video_path, content_threshold=27.0, fade_threshold=12.0,
             dedup_window=15):
    """
    In production you can add BOTH detectors to one SceneManager
    (sm.add_detector(ContentDetector(27)); sm.add_detector(ThresholdDetector()))
    and get the merged union directly. Here we read them separately so each
    boundary keeps clean provenance -- a fade stays labelled a fade, even though
    a fade-to-black also spikes the content signal.
    """
    stats = StatsManager()

    # --- ContentDetector: hard cuts (+ caches the content signal) ---
    mgr_c = SceneManager(stats_manager=stats)
    mgr_c.add_detector(ContentDetector(threshold=content_threshold))
    mgr_c.detect_scenes(open_video(video_path), show_progress=False)
    cut_frames = _boundaries(mgr_c)

    # --- ThresholdDetector: fades to/from black ---
    mgr_t = SceneManager()
    mgr_t.add_detector(ThresholdDetector(threshold=fade_threshold))
    mgr_t.detect_scenes(open_video(video_path), show_progress=False)
    fade_frames = _boundaries(mgr_t)

    # per-frame content signal from the cache
    content_val = {}
    for fn in range(0, max(cut_frames + fade_frames + [0]) + 400):
        try:
            v = stats.get_metrics(fn, ["content_val"])[0]
            if v is not None:
                content_val[fn] = float(v)
        except Exception:
            pass

    # merge: fades take precedence, then add cuts that aren't near a fade
    events = [{"frame": f, "type": "fade", "src": "base"} for f in fade_frames]
    fade_set = list(fade_frames)
    for f in cut_frames:
        if all(abs(f - ff) > dedup_window for ff in fade_set):
            events.append({"frame": f, "type": "cut", "src": "base"})

    events.sort(key=lambda e: e["frame"])
    return events, content_val


if __name__ == "__main__":
    import sys
    ev, _ = run_base(sys.argv[1] if len(sys.argv) > 1 else "clip.mp4")
    for e in ev:
        print(e)

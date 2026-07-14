"""
router.py  --  optional plateau router to a learned model (TransNetV2).

Use the cheap content signal to find CANDIDATE windows -- a sustained, moderate
plateau that is neither a spike (hard cut) nor flat (within a shot) -- and hand
only those short windows to TransNetV2. You pay GPU cost only where a gradual
transition is plausible, not on the whole video.

Just as important for a production pipeline: if TransNetV2 is unreachable, we LOG
A WARNING and fall back, rather than skipping silently. A silent skip is exactly
how "the service was down and we lost three scenes, with no error" happens.
"""
import logging

log = logging.getLogger("scene.router")


def find_candidate_windows(content_val, Ts=2.5, min_len=10, pad=8,
                           hard_cut_level=27.0):
    """Return [(start, end)] windows worth sending to a learned model."""
    frames = sorted(content_val)
    windows, run_start, n_active = [], None, 0
    for f in frames:
        v = content_val[f]
        if Ts <= v < hard_cut_level:
            if run_start is None:
                run_start = f
            n_active += 1
        else:
            if run_start is not None and n_active >= min_len:
                windows.append((run_start - pad, f + pad))
            run_start, n_active = None, 0
    if run_start is not None and n_active >= min_len:
        windows.append((run_start - pad, frames[-1] + pad))
    return windows


def confirm_with_transnet(video_path, windows, transnet_fn=None):
    """
    transnet_fn(video_path, start, end) -> list[int] boundary frames.
    Pass your real TransNetV2 wrapper. If None / unreachable, degrade loudly.
    """
    if transnet_fn is None:
        log.warning("TransNetV2 not available: %d candidate window(s) NOT "
                    "confirmed. Gradual transitions in these windows may be "
                    "missed. Falling back to twin-comparison.", len(windows))
        return []
    out = []
    for (s, e) in windows:
        try:
            out.extend({"frame": b, "type": "dissolve", "src": "transnet"}
                       for b in transnet_fn(video_path, s, e))
        except Exception as ex:
            log.warning("TransNetV2 failed on window (%d,%d): %s -- skipping.",
                        s, e, ex)
    return out

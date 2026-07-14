"""
twin_comparison.py  --  ML-free dissolve detector (Zhang et al., 1993).

A single-threshold detector asks "did THIS frame differ a lot from the last?".
A dissolve never does -- each frame's change is small. Twin-comparison instead
uses TWO thresholds and ACCUMULATION:

    Ts  (start)  : a low threshold. Change above Ts means "something is happening".
    Th  (total)  : the accumulated change a real transition must reach
                   (comparable to a hard cut's single-frame jump).

When the content signal rises above Ts we start summing consecutive frames. If the
running sum reaches Th while the elevation is sustained for at least `min_len`
frames, we declare a gradual transition over that span. If the signal falls back
below Ts before the sum gets there, it was just motion -- discard it.

The point: it measures the INTEGRAL of change over time, not the derivative
between two frames. That accumulated sum is exactly the signal a threshold
detector throws away.

Input:  content_val  -- dict {frame_number: float} from base_detector.run_base
Output: list of {"frame": center, "start", "end", "type": "dissolve", "src": "twin"}
"""


def find_dissolves(content_val, Ts=2.5, Th=40.0, min_len=10, max_len=90,
                   gap_tolerance=3, hard_cut_level=27.0):
    frames = sorted(content_val)
    events = []

    run_start = None       # first frame of the current candidate
    acc = 0.0              # accumulated content change
    n_active = 0           # frames actually above Ts in this run
    gap = 0                # consecutive frames currently below Ts

    def close_run(end_frame):
        nonlocal run_start, acc, n_active, gap
        if run_start is not None and n_active >= min_len and acc >= Th:
            center = (run_start + end_frame) // 2
            events.append({"frame": center, "start": run_start,
                           "end": end_frame, "type": "dissolve", "src": "twin"})
        run_start = None
        acc = 0.0
        n_active = 0
        gap = 0

    for f in frames:
        v = content_val[f]

        # A single-frame spike above the hard-cut level is a CUT, not a dissolve;
        # it belongs to the base detector. End any candidate cleanly.
        if v >= hard_cut_level:
            close_run(f - 1)
            continue

        if v >= Ts:
            if run_start is None:
                run_start = f
            acc += v
            n_active += 1
            gap = 0
            # cap runaway runs (a long, busy shot shouldn't sum into a "dissolve")
            if (f - run_start) > max_len:
                close_run(f)
        else:
            if run_start is not None:
                gap += 1
                if gap > gap_tolerance:
                    close_run(f - gap)

    close_run(frames[-1] if frames else 0)
    return events


if __name__ == "__main__":
    import sys, json
    cv = {int(k): v for k, v in json.load(open(sys.argv[1])).items()}
    for e in find_dissolves(cv):
        print(e)

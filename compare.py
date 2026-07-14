"""
Compare shot-boundary predictions from multiple tools on one video.

Reads every results/<stem>.<tool>.json for the given video stem and prints:
  - per-tool boundary counts
  - a consensus table: each detected boundary (clustered within --tolerance
    frames) and which tools found it
  - if results/gt/<stem>.gt.json exists, also P/R/F1 per tool (via metrics.py)

Usage:
    python compare.py sintel_trailer-1080p --tolerance 5
    python compare.py sintel_trailer-1080p --tolerance 5 --tools pyscenedetect transnetv2 autoshot
"""
import argparse
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
GT_DIR = RESULTS_DIR / "gt"
ALL_TOOLS = ["pyscenedetect", "transnetv2", "autoshot"]


def load_boundaries(stem, tool):
    p = RESULTS_DIR / f"{stem}.{tool}.json"
    if not p.exists():
        return None
    return sorted(b["frame"] for b in json.loads(p.read_text())["boundaries"])


def cluster(all_preds, tolerance):
    """Merge boundaries across tools that fall within `tolerance` frames into
    one consensus event. Returns list of (representative_frame, {tool: frame})."""
    events = []  # each: {"frames": [ints], "tools": {tool: frame}}
    flat = sorted((f, t) for t, fs in all_preds.items() for f in fs)
    for frame, tool in flat:
        placed = False
        for ev in events:
            if abs(frame - (sum(ev["frames"]) / len(ev["frames"]))) <= tolerance:
                ev["frames"].append(frame)
                ev["tools"][tool] = frame
                placed = True
                break
        if not placed:
            events.append({"frames": [frame], "tools": {tool: frame}})
    events.sort(key=lambda e: sum(e["frames"]) / len(e["frames"]))
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem", help="video stem, e.g. sintel_trailer-1080p")
    ap.add_argument("--tolerance", type=int, default=5)
    ap.add_argument("--tools", nargs="+", default=None,
                    help="subset of tools (default: whatever result files exist)")
    a = ap.parse_args()

    tools = a.tools or [t for t in ALL_TOOLS if load_boundaries(a.stem, t) is not None]
    preds = {t: load_boundaries(a.stem, t) for t in tools}
    preds = {t: v for t, v in preds.items() if v is not None}

    if not preds:
        print(f"No result files found for '{a.stem}' in {RESULTS_DIR}")
        return

    print(f"\nVideo: {a.stem}   (tolerance ±{a.tolerance} frames)\n")
    print("Per-tool boundary counts:")
    for t, fs in preds.items():
        print(f"  {t:14s} {len(fs):3d}")
    print()

    events = cluster(preds, a.tolerance)
    header = "frame   " + "  ".join(f"{t[:11]:>11s}" for t in preds)
    print("Consensus table (✓ = tool fired near this boundary):")
    print("  " + header)
    n_all = 0
    for ev in events:
        rep = int(round(sum(ev["frames"]) / len(ev["frames"])))
        cells = []
        for t in preds:
            cells.append(f"{ev['tools'][t]:>11d}" if t in ev["tools"] else f"{'·':>11s}")
        if len(ev["tools"]) == len(preds):
            n_all += 1
        print(f"  {rep:<7d} " + "  ".join(cells))
    print()

    # agreement summary
    only = {t: 0 for t in preds}
    for ev in events:
        if len(ev["tools"]) == 1:
            only[list(ev["tools"])[0]] += 1
    print(f"Total distinct boundaries: {len(events)}")
    print(f"Found by ALL tools:        {n_all}")
    for t in preds:
        print(f"Unique to {t:14s}   {only[t]}")

    # optional scoring
    if (GT_DIR / f"{a.stem}.gt.json").exists():
        print("\nGround truth found — run per-tool scoring with:")
        for t in preds:
            print(f"  python metrics.py --tool {t} --tolerance {a.tolerance} --by-type")
    else:
        print(f"\n(No ground truth at results/gt/{a.stem}.gt.json — showing agreement only.)")


if __name__ == "__main__":
    main()

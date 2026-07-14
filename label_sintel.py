"""
Frame-accurate shot-boundary labeler (OpenCV GUI).

Step through a video and mark where each new shot begins, tagging it as a hard
cut or a gradual transition. Writes results/gt/<stem>.gt.json in the exact
format metrics.py expects.

Run (on your Mac, inside the venv):
    python label_sintel.py                       # defaults to data/sintel_trailer-1080p.mp4
    python label_sintel.py data/other_clip.mp4

Keys (focus the video window, not the terminal):
    space        play / pause
    d  or  →     next frame          a  or  ←     previous frame
    .            jump +25 frames      ,            jump -25 frames
    c            mark CURRENT frame as a hard cut
    g            mark CURRENT frame as a gradual transition (mark the MIDPOINT)
    u            undo last mark
    RETURN       save now (keeps going)
    q  or  ESC   save and quit

Notes:
- "Frame where the new shot begins" for a cut; the visual midpoint for a dissolve/fade.
- Existing marks load from the .gt.json if present, so you can resume.
- Needs a desktop (OpenCV window). If you're headless, use the terminal fallback
  at the bottom: python label_sintel.py --list  to print current marks.
"""
import argparse
import json
import sys
from pathlib import Path

RESULTS_GT = Path(__file__).parent / "results" / "gt"
RESULTS_GT.mkdir(parents=True, exist_ok=True)


def gt_path(video_path):
    return RESULTS_GT / f"{Path(video_path).stem}.gt.json"


def load_marks(video_path):
    p = gt_path(video_path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    # keep only real boundary dicts; ignore template _todo notes but preserve type
    return {int(b["frame"]): b.get("type", "cut")
            for b in data.get("boundaries", []) if "frame" in b}


def save_marks(video_path, marks, fps):
    p = gt_path(video_path)
    boundaries = [{"frame": f, "type": t} for f, t in sorted(marks.items())]
    p.write_text(json.dumps({
        "video": Path(video_path).name,
        "_fps": fps,
        "_labeled_with": "label_sintel.py",
        "boundaries": boundaries,
    }, indent=2))
    n_cut = sum(1 for t in marks.values() if t == "cut")
    n_grad = sum(1 for t in marks.values() if t == "gradual")
    print(f"[saved] {len(marks)} marks ({n_cut} cut, {n_grad} gradual) -> {p}")


def run_gui(video_path):
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open {video_path}")
        sys.exit(1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    marks = load_marks(video_path)
    print(f"{Path(video_path).name}: {total} frames @ {fps:.2f} fps. "
          f"Loaded {len(marks)} existing marks.")

    idx, playing, last = 0, False, None
    win = "labeler — c=cut  g=gradual  u=undo  space=play  ,/.=±25  q=save&quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def show(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            return
        h = frame.shape[0]
        tag = marks.get(i)
        banner = f"frame {i}/{total-1}   t={i/fps:5.2f}s"
        if tag:
            banner += f"   <<< {tag.upper()} >>>"
        color = (0, 0, 255) if tag == "cut" else (0, 200, 0) if tag == "gradual" else (255, 255, 255)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(frame, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        # tick marks along the bottom for all labeled frames
        for f, t in marks.items():
            x = int(f / max(total - 1, 1) * (frame.shape[1] - 1))
            c = (0, 0, 255) if t == "cut" else (0, 200, 0)
            cv2.line(frame, (x, h - 6), (x, h - 1), c, 2)
        cv2.imshow(win, frame)

    while True:
        show(idx)
        delay = int(1000 / fps) if playing else 0
        k = cv2.waitKey(delay) & 0xFF

        if playing and k == 255:  # no key during playback
            idx = min(idx + 1, total - 1)
            if idx >= total - 1:
                playing = False
            continue

        if k in (ord('q'), 27):        # q / ESC
            break
        elif k == ord(' '):
            playing = not playing
        elif k in (ord('d'), 83):      # d / right
            idx = min(idx + 1, total - 1)
        elif k in (ord('a'), 81):      # a / left
            idx = max(idx - 1, 0)
        elif k == ord('.'):
            idx = min(idx + 25, total - 1)
        elif k == ord(','):
            idx = max(idx - 25, 0)
        elif k == ord('c'):
            marks[idx] = "cut"; last = idx
            print(f"  cut     @ {idx}")
        elif k == ord('g'):
            marks[idx] = "gradual"; last = idx
            print(f"  gradual @ {idx}")
        elif k == ord('u') and last is not None and last in marks:
            t = marks.pop(last); print(f"  undo {t} @ {last}"); last = None
        elif k == 13:                  # RETURN
            save_marks(video_path, marks, fps)

    cap.release()
    cv2.destroyAllWindows()
    save_marks(video_path, marks, fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", default="data/sintel_trailer-1080p.mp4")
    ap.add_argument("--list", action="store_true", help="print current marks and exit")
    a = ap.parse_args()

    video = Path(a.video)
    if not video.is_absolute():
        video = Path(__file__).parent / video

    if a.list:
        marks = load_marks(video)
        for f, t in sorted(marks.items()):
            print(f"  {f:6d}  {t}")
        print(f"total: {len(marks)}")
        return

    if not video.exists():
        print(f"Video not found: {video}")
        sys.exit(1)
    run_gui(video)


if __name__ == "__main__":
    main()

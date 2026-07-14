#!/usr/bin/env bash
# Fetch the AutoShot research repo + weights so harness.py --tool autoshot works.
# AutoShot has no pip package; the model class and checkpoint are distributed
# via the authors' GitHub + Google Drive / Baidu.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXT="$HERE/external"
REPO="$EXT/AutoShot"
CKPT="$REPO/ckpt_0_200_0.pth"
MODEL_PY="supernet_flattransf_3_8_8_8_13_12_0_16_60.py"

# The single checkpoint we need for inference. This is a FILE id, not the folder.
# (Downloading the whole Drive folder pulls the ~30GB SHOT training set — we do NOT want that.)
CKPT_FILE_ID="1UNdegddbJDT_NwoYxyOj4QB8RLff-2g3"

mkdir -p "$EXT"

# 1. Clone the model code (small; weights are NOT in the repo).
#    NOTE: check for the MODEL FILE, not just the directory. gdown may have
#    already created external/AutoShot to hold the weights, in which case a
#    plain `-d "$REPO"` check would skip the clone and leave you with no code
#    (the "No module named supernet_flattransf_..." error).
if [ ! -f "$REPO/$MODEL_PY" ]; then
  if [ -d "$REPO/.git" ]; then
    echo "[setup] repo present but model file missing; pulling ..."
    git -C "$REPO" pull --ff-only || true
  else
    echo "[setup] cloning AutoShot into a temp dir, then copying code in ..."
    TMP_CLONE="$(mktemp -d)"
    git clone --depth 1 https://github.com/wentaozhu/AutoShot.git "$TMP_CLONE/AutoShot"
    # flatten: model .py lives at the clone root (or a subdir); copy all .py to REPO root
    found="$(find "$TMP_CLONE/AutoShot" -name "$MODEL_PY" -print -quit 2>/dev/null || true)"
    src_dir="${found:+$(dirname "$found")}"
    src_dir="${src_dir:-$TMP_CLONE/AutoShot}"
    cp "$src_dir"/*.py "$REPO"/ 2>/dev/null || true
    rm -rf "$TMP_CLONE"
  fi
else
  echo "[setup] AutoShot model code already present at $REPO"
fi

# 2. Weights: ckpt_0_200_0.pth (~57MB). Pull ONLY this file by its Drive file id.
#    Mirror: Baidu  https://pan.baidu.com/s/1CdCVNzFdF3U6I4ajfejYNQ  passcode: sfkq
if [ ! -f "$CKPT" ]; then
  if command -v gdown >/dev/null 2>&1; then
    echo "[setup] downloading checkpoint (single file, ~57MB) ..."
    gdown "$CKPT_FILE_ID" -O "$CKPT" || true
  else
    echo "[setup] gdown not found. Install with: pip install gdown"
  fi
fi

# 3. Runtime dep the model needs.
if ! python -c "import einops" >/dev/null 2>&1; then
  echo "[setup] installing einops ..."
  pip install einops || true
fi

if [ -f "$CKPT" ] && [ -f "$REPO/$MODEL_PY" ]; then
  echo "[setup] OK: model code + weights present."
else
  cat <<EOF

[setup] ACTION NEEDED:
  Model file present: $( [ -f "$REPO/$MODEL_PY" ] && echo yes || echo NO )
  Weights present:    $( [ -f "$CKPT" ] && echo yes || echo NO )

  If weights are missing, download ONLY ckpt_0_200_0.pth (do NOT grab the folder):
    Google Drive file: https://drive.google.com/uc?id=$CKPT_FILE_ID
    Baidu:             https://pan.baidu.com/s/1CdCVNzFdF3U6I4ajfejYNQ  (passcode: sfkq)
  Place it at:
    $CKPT

EOF
fi

echo "[setup] done. Test with:"
echo "  python harness.py data/sintel_trailer-1080p.mp4 --tool autoshot"

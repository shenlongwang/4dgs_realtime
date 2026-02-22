#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT="${ROOT_DIR}/dataset/coffee_martini/cam00.mp4"
OUT_DIR="${ROOT_DIR}/outputs/coffee_martini_cam00"

python "${ROOT_DIR}/code/decompose_h264.py" \
  --input "${INPUT}" \
  --output-dir "${OUT_DIR}" \
  --compute-ssim

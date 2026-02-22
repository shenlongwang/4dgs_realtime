#!/usr/bin/env python3
import argparse
import logging
from pathlib import Path
from typing import Dict, Optional

import cv2

from pipeline_utils import StageTimer, load_json, mark_stage_done, psnr_uint8, save_json, setup_logging, ssim_uint8_global


def _load_rgb(path: Path):
    im_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im_bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)


def run(
    sequence: str,
    processed_root: Path,
    renders_root: Path,
    gt_camera_id: Optional[str],
    max_frames: Optional[int],
) -> Dict:
    cam_meta = load_json(processed_root / sequence / "cameras.json")
    cam_map = {c["camera_id"]: c for c in cam_meta["cameras"]}
    if gt_camera_id is None:
        gt_camera_id = "cam00" if "cam00" in cam_map else cam_meta["cameras"][0]["camera_id"]
    if gt_camera_id not in cam_map:
        raise ValueError(f"gt_camera_id {gt_camera_id} not found")

    gt_dir = processed_root / sequence / "frames" / gt_camera_id
    pred_dir = renders_root / sequence / "B_fixed"

    gt_frames = sorted(gt_dir.glob("*.png"))
    pred_frames = sorted(pred_dir.glob("frame_*.png"))
    n = min(len(gt_frames), len(pred_frames))
    if max_frames is not None:
        n = min(n, max_frames)
    if n == 0:
        raise RuntimeError("No overlapping frames for evaluation")

    per_frame = []
    psnr_vals = []
    ssim_vals = []
    for i in range(n):
        gt = _load_rgb(gt_frames[i])
        pr = _load_rgb(pred_frames[i])
        if gt.shape != pr.shape:
            pr = cv2.resize(pr, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

        p = psnr_uint8(pr, gt)
        s = ssim_uint8_global(pr, gt)
        psnr_vals.append(p)
        ssim_vals.append(s)
        per_frame.append(
            {
                "frame": i,
                "gt": str(gt_frames[i]),
                "pred": str(pred_frames[i]),
                "psnr": p,
                "ssim": s,
            }
        )

    out = {
        "sequence": sequence,
        "gt_camera_id": gt_camera_id,
        "num_frames": n,
        "avg_psnr": float(sum(psnr_vals) / len(psnr_vals)),
        "avg_ssim": float(sum(ssim_vals) / len(ssim_vals)),
        "per_frame": per_frame,
    }
    save_json(renders_root / sequence / "metrics.json", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PSNR/SSIM for fixed-view renders.")
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--processed-root", default="processed")
    parser.add_argument("--renders-root", default="renders")
    parser.add_argument("--gt-camera-id", default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)

    marker = Path(args.renders_root) / args.sequence / ".eval_done.json"
    if marker.exists() and not args.overwrite:
        logging.info("Eval marker found: %s", marker)
        return

    with StageTimer("eval") as t:
        meta = run(
            sequence=args.sequence,
            processed_root=Path(args.processed_root),
            renders_root=Path(args.renders_root),
            gt_camera_id=args.gt_camera_id,
            max_frames=args.max_frames,
        )
    meta["seconds"] = t.seconds
    mark_stage_done(marker, meta)
    logging.info("Eval stage done in %.3fs", t.seconds)


if __name__ == "__main__":
    main()

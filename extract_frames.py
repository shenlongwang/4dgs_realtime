#!/usr/bin/env python3
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

import cv2

from pipeline_utils import (
    StageTimer,
    camera_from_poses_bounds,
    ensure_dir,
    load_poses_bounds,
    mark_stage_done,
    save_json,
    setup_logging,
    sorted_camera_files,
)


def _parse_camera_ids(camera_arg: Optional[str], available: List[str]) -> List[str]:
    if not camera_arg:
        return available
    req = [c.strip() for c in camera_arg.split(",") if c.strip()]
    missing = sorted(set(req) - set(available))
    if missing:
        raise ValueError(f"Requested camera ids not found: {missing}")
    return req


def run(
    sequence_dir: Path,
    output_root: Path,
    camera_ids: Optional[str],
    max_frames: Optional[int],
    overwrite: bool,
) -> Dict:
    poses_path = sequence_dir / "poses_bounds.npy"
    if not poses_path.exists():
        raise FileNotFoundError(f"Missing {poses_path}")

    camera_files = sorted_camera_files(sequence_dir)
    if not camera_files:
        raise FileNotFoundError(f"No cam*.mp4 found in {sequence_dir}")

    pb = load_poses_bounds(poses_path)
    camera_meta = camera_from_poses_bounds(pb, camera_files)

    all_ids = [c["camera_id"] for c in camera_meta["cameras"]]
    selected_ids = _parse_camera_ids(camera_ids, all_ids)

    out_seq = output_root / sequence_dir.name
    frames_root = out_seq / "frames"
    ensure_dir(frames_root)

    per_camera = []
    global_frame_count = None

    for cam in camera_meta["cameras"]:
        cid = cam["camera_id"]
        if cid not in selected_ids:
            continue
        in_path = Path(cam["file"])
        cam_dir = frames_root / cid
        ensure_dir(cam_dir)

        existing = sorted(cam_dir.glob("*.png"))
        if existing and not overwrite:
            frame_count = len(existing)
            per_camera.append({"camera_id": cid, "frames": frame_count, "status": "skipped_existing"})
            if global_frame_count is None:
                global_frame_count = frame_count
            else:
                global_frame_count = min(global_frame_count, frame_count)
            continue

        if overwrite:
            for p in cam_dir.glob("*.png"):
                p.unlink()

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {in_path}")

        frame_idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            out_path = cam_dir / f"{frame_idx:06d}.png"
            cv2.imwrite(str(out_path), frame_bgr)
            frame_idx += 1
            if max_frames is not None and frame_idx >= max_frames:
                break
        cap.release()

        per_camera.append({"camera_id": cid, "frames": frame_idx, "status": "extracted"})
        if global_frame_count is None:
            global_frame_count = frame_idx
        else:
            global_frame_count = min(global_frame_count, frame_idx)

    selected_cameras = [c for c in camera_meta["cameras"] if c["camera_id"] in selected_ids]
    out_camera_json = out_seq / "cameras.json"
    save_json(
        out_camera_json,
        {
            "sequence": sequence_dir.name,
            "frame_count": int(global_frame_count or 0),
            "selected_camera_ids": selected_ids,
            "cameras": selected_cameras,
            "pose_source": str(poses_path),
            "convention": "LLFF pose interpreted as c2w; intrinsics from hwf in poses_bounds",
        },
    )

    return {
        "sequence": sequence_dir.name,
        "frames_root": str(frames_root),
        "camera_json": str(out_camera_json),
        "frame_count": int(global_frame_count or 0),
        "selected_camera_ids": selected_ids,
        "per_camera": per_camera,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames and camera metadata from Neural3DVideo sequence.")
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--output-root", default="processed")
    parser.add_argument("--camera-ids", default=None, help="Comma-separated, e.g. cam00,cam01")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    sequence_dir = Path(args.dataset_root) / args.sequence
    marker = Path(args.output_root) / args.sequence / ".extract_done.json"
    if marker.exists() and not args.overwrite:
        logging.info("Extraction marker found: %s", marker)
        return

    with StageTimer("extract") as t:
        meta = run(
            sequence_dir=sequence_dir,
            output_root=Path(args.output_root),
            camera_ids=args.camera_ids,
            max_frames=args.max_frames,
            overwrite=args.overwrite,
        )
    meta["seconds"] = t.seconds
    mark_stage_done(marker, meta)
    logging.info("Extraction stage done in %.3fs", t.seconds)


if __name__ == "__main__":
    main()

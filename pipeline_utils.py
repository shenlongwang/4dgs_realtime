#!/usr/bin/env python3
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import cv2
import numpy as np


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, data: Dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def stage_done(marker_path: Path) -> bool:
    return marker_path.exists()


def mark_stage_done(marker_path: Path, payload: Dict) -> None:
    save_json(marker_path, payload)


class StageTimer:
    def __init__(self, name: str):
        self.name = name
        self.start = 0.0
        self.end = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.end = time.perf_counter()

    @property
    def seconds(self) -> float:
        if self.end == 0.0:
            return time.perf_counter() - self.start
        return self.end - self.start


def sorted_camera_files(sequence_dir: Path) -> List[Path]:
    cams = sorted(sequence_dir.glob("cam*.mp4"))
    return cams


def load_poses_bounds(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 2 or arr.shape[1] < 17:
        raise ValueError(f"Unexpected poses_bounds shape: {arr.shape}")
    return arr


def llff_pose_to_c2w(pose_3x5: np.ndarray) -> np.ndarray:
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :4] = pose_3x5[:, :4]
    return c2w


def camera_from_poses_bounds(poses_bounds: np.ndarray, camera_files: List[Path]) -> Dict:
    poses = poses_bounds[:, :15].reshape(-1, 3, 5)
    bds = poses_bounds[:, -2:]
    if len(camera_files) != poses.shape[0]:
        raise ValueError(
            f"Camera file count {len(camera_files)} != pose count {poses.shape[0]}"
        )

    cameras = []
    for i, cam_path in enumerate(camera_files):
        pose = poses[i]
        h, w, f = pose[:, 4]
        c2w = llff_pose_to_c2w(pose)
        w2c = np.linalg.inv(c2w)
        k = np.array(
            [[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        cameras.append(
            {
                "camera_id": cam_path.stem,
                "index": i,
                "file": str(cam_path),
                "height": int(round(float(h))),
                "width": int(round(float(w))),
                "focal": float(f),
                "K": k.tolist(),
                "c2w": c2w.tolist(),
                "w2c": w2c.tolist(),
                "bounds": bds[i].tolist(),
            }
        )

    return {"num_cameras": len(cameras), "cameras": cameras}


def read_video_frames(video_path: Path, max_frames: Optional[int] = None) -> Iterable[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    count = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            yield frame_rgb
            count += 1
            if max_frames is not None and count >= max_frames:
                break
    finally:
        cap.release()


def write_video_from_frames(frame_paths: List[Path], output_path: Path, fps: int = 30) -> None:
    if not frame_paths:
        raise ValueError(f"No frames to write for {output_path}")
    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Failed to read frame: {frame_paths[0]}")
    h, w = first.shape[:2]
    ensure_dir(output_path.parent)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (w, h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {output_path}")

    try:
        for fp in frame_paths:
            frame = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"Failed to read frame: {fp}")
            if frame.shape[0] != h or frame.shape[1] != w:
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
            writer.write(frame)
    finally:
        writer.release()


def psnr_uint8(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.astype(np.float64)
    b_f = b.astype(np.float64)
    mse = np.mean((a_f - b_f) ** 2)
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * np.log10(255.0) - 10.0 * np.log10(mse))


def ssim_uint8_global(a: np.ndarray, b: np.ndarray) -> float:
    # Global SSIM (not windowed) to avoid optional dependency on scikit-image.
    a_f = a.astype(np.float64)
    b_f = b.astype(np.float64)

    if a_f.ndim == 3:
        vals = [ssim_uint8_global(a_f[..., c], b_f[..., c]) for c in range(a_f.shape[2])]
        return float(np.mean(vals))

    mu_x = float(np.mean(a_f))
    mu_y = float(np.mean(b_f))
    sigma_x = float(np.var(a_f))
    sigma_y = float(np.var(b_f))
    sigma_xy = float(np.mean((a_f - mu_x) * (b_f - mu_y)))

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    if den == 0.0:
        return 1.0
    return float(num / den)


def as_bool_env(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.lower() in {"1", "true", "yes", "on"}

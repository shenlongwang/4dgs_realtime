#!/usr/bin/env python3
"""H.264 decomposition diagnostics for RGB videos (streaming, memory-safe)."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import av
import cv2
import numpy as np

try:
    from skimage.metrics import structural_similarity as skimage_ssim
except Exception:  # pragma: no cover
    skimage_ssim = None


X264_SETTINGS: Dict[str, str] = {
    "c:v": "libx264",
    "preset": "veryfast",
    "crf": "23",
    "pix_fmt": "yuv420p",
    "g": "30",
    "keyint_min": "30",
    "sc_threshold": "0",
    "bf": "0",
    "refs": "1",
    "x264-params": "no-scenecut=1:open-gop=0:rc-lookahead=0:sync-lookahead=0",
}


@dataclass
class FeaturePacket:
    frame_idx: int
    is_keyframe: bool
    keyframe_rgb: Optional[np.ndarray]
    motion_grid: np.ndarray
    motion_valid: np.ndarray
    residual_rgb: np.ndarray


class RGBFeatureCodec:
    """Scaffold for future GSplat attribute packetization."""

    def encode_features(
        self,
        frame_idx: int,
        is_keyframe: bool,
        decoded_rgb: np.ndarray,
        prediction_rgb: np.ndarray,
        motion_grid: np.ndarray,
        motion_valid: np.ndarray,
    ) -> FeaturePacket:
        keyframe_rgb = decoded_rgb.copy() if is_keyframe else None
        residual_rgb = (
            np.zeros_like(decoded_rgb, dtype=np.int16)
            if is_keyframe
            else decoded_rgb.astype(np.int16) - prediction_rgb.astype(np.int16)
        )
        return FeaturePacket(frame_idx, is_keyframe, keyframe_rgb, motion_grid.copy(), motion_valid.copy(), residual_rgb)

    def decode_features(self, packet: FeaturePacket, prediction_rgb: np.ndarray) -> np.ndarray:
        if packet.is_keyframe:
            assert packet.keyframe_rgb is not None
            return packet.keyframe_rgb.copy()
        recon = prediction_rgb.astype(np.int16) + packet.residual_rgb
        return np.clip(recon, 0, 255).astype(np.uint8)


def run_cmd(cmd):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def encode_h264(input_path: Path, encoded_path: Path) -> None:
    cmd = ["ffmpeg", "-y", "-i", str(input_path)]
    for k, v in X264_SETTINGS.items():
        cmd.extend([f"-{k}", v])
    cmd.extend([str(encoded_path), "-loglevel", "error"])
    run_cmd(cmd)


def get_video_info(video_path: Path) -> Tuple[int, int, float, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if fps <= 0:
        fps = 30.0
    return h, w, fps, n


def build_prediction_and_motion(
    decoded: np.ndarray,
    prev_ref: Optional[np.ndarray],
    is_key: bool,
    mvs,
    block_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = decoded.shape[:2]
    hb = math.ceil(h / block_size)
    wb = math.ceil(w / block_size)

    pred = np.zeros_like(decoded)
    if prev_ref is not None and not is_key:
        pred[:] = prev_ref

    motion_grid = np.zeros((hb, wb, 2), dtype=np.float32)
    motion_valid = np.zeros((hb, wb), dtype=np.uint8)

    if prev_ref is None or is_key or mvs is None:
        return pred, motion_grid, motion_valid

    for mv in mvs:
        if mv.motion_scale == 0:
            continue
        dx = mv.motion_x / mv.motion_scale
        dy = mv.motion_y / mv.motion_scale

        dst_x0 = int(mv.dst_x)
        dst_y0 = int(mv.dst_y)
        bw = int(mv.w)
        bh = int(mv.h)
        if bw <= 0 or bh <= 0:
            continue

        dst_x1 = min(w, dst_x0 + bw)
        dst_y1 = min(h, dst_y0 + bh)
        if dst_x0 >= w or dst_y0 >= h or dst_x1 <= 0 or dst_y1 <= 0:
            continue
        dst_x0 = max(0, dst_x0)
        dst_y0 = max(0, dst_y0)

        src_x0 = int(round(dst_x0 + dx))
        src_y0 = int(round(dst_y0 + dy))
        src_x1 = src_x0 + (dst_x1 - dst_x0)
        src_y1 = src_y0 + (dst_y1 - dst_y0)

        src_x0 = max(0, min(w, src_x0))
        src_y0 = max(0, min(h, src_y0))
        src_x1 = max(0, min(w, src_x1))
        src_y1 = max(0, min(h, src_y1))

        copy_w = min(dst_x1 - dst_x0, src_x1 - src_x0)
        copy_h = min(dst_y1 - dst_y0, src_y1 - src_y0)
        if copy_w <= 0 or copy_h <= 0:
            continue

        pred[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = prev_ref[
            src_y0 : src_y0 + copy_h,
            src_x0 : src_x0 + copy_w,
        ]

        gx0 = max(0, dst_x0 // block_size)
        gx1 = min(wb, math.ceil(dst_x1 / block_size))
        gy0 = max(0, dst_y0 // block_size)
        gy1 = min(hb, math.ceil(dst_y1 / block_size))
        if gx1 > gx0 and gy1 > gy0:
            motion_grid[gy0:gy1, gx0:gx1, 0] = dx
            motion_grid[gy0:gy1, gx0:gx1, 1] = dy
            motion_valid[gy0:gy1, gx0:gx1] = 1

    return pred, motion_grid, motion_valid


def overlay_motion(frame_rgb, motion_grid, motion_valid, block_size, is_key, stride_blocks):
    vis = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    h, w = frame_rgb.shape[:2]
    if is_key:
        cv2.putText(vis, "I-frame", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3, cv2.LINE_AA)
        return vis

    hb, wb = motion_valid.shape
    for gy in range(0, hb, stride_blocks):
        for gx in range(0, wb, stride_blocks):
            if motion_valid[gy, gx] == 0:
                continue
            dx, dy = motion_grid[gy, gx]
            if abs(dx) + abs(dy) < 0.25:
                continue
            cx = int(min(w - 1, gx * block_size + block_size / 2))
            cy = int(min(h - 1, gy * block_size + block_size / 2))
            ex = int(np.clip(cx + dx, 0, w - 1))
            ey = int(np.clip(cy + dy, 0, h - 1))
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 255, 255), 1, tipLength=0.2)
    cv2.putText(vis, "P-frame MVs", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 200, 255), 3, cv2.LINE_AA)
    return vis


def residual_to_vis(residual_rgb):
    residual_luma = residual_rgb.astype(np.float32).mean(axis=2)
    clip_val = 64.0
    signed = np.clip(residual_luma, -clip_val, clip_val)
    norm = ((signed + clip_val) / (2.0 * clip_val) * 255.0).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)


def psnr(a, b):
    err = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(err * err))
    if mse == 0.0:
        return 99.0
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def write_npz_from_npy(npz_path: Path, name_to_npy: Dict[str, Path]) -> None:
    with zipfile.ZipFile(npz_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name, npy_path in name_to_npy.items():
            zf.write(npy_path, arcname=f"{name}.npy")


def main():
    parser = argparse.ArgumentParser(description="Decompose H.264 into keyframe/motion/residual tensors")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoded-name", type=str, default="encoded_h264.mp4")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--arrow-stride-blocks", type=int, default=4)
    parser.add_argument("--compute-ssim", action="store_true")
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    encoded_path = out_dir / args.encoded_name
    encode_h264(args.input, encoded_path)

    h, w, fps, n_src = get_video_info(args.input)
    n_total = n_src if args.max_frames is None else min(n_src, args.max_frames)

    hb = math.ceil(h / args.block_size)
    wb = math.ceil(w / args.block_size)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    motion_writer = cv2.VideoWriter(str(out_dir / "viz_motion.mp4"), fourcc, fps, (w, h))
    residual_writer = cv2.VideoWriter(str(out_dir / "viz_residual.mp4"), fourcc, fps, (w, h))
    recon_writer = cv2.VideoWriter(str(out_dir / "recon.mp4"), fourcc, fps, (w, h))
    if not (motion_writer.isOpened() and residual_writer.isOpened() and recon_writer.isOpened()):
        raise RuntimeError("Could not initialize one or more video writers")

    tensor_dir = out_dir / "tensor_tmp"
    if tensor_dir.exists():
        shutil.rmtree(tensor_dir)
    tensor_dir.mkdir(parents=True, exist_ok=True)

    frame_types_npy = tensor_dir / "frame_types.npy"
    motion_field_npy = tensor_dir / "motion_field.npy"
    motion_valid_npy = tensor_dir / "motion_valid.npy"
    residual_npy = tensor_dir / "residual_rgb.npy"

    frame_types = np.lib.format.open_memmap(frame_types_npy, mode="w+", dtype=np.uint8, shape=(n_total,))
    motion_field = np.lib.format.open_memmap(motion_field_npy, mode="w+", dtype=np.float32, shape=(n_total, hb, wb, 2))
    motion_valid = np.lib.format.open_memmap(motion_valid_npy, mode="w+", dtype=np.uint8, shape=(n_total, hb, wb))
    residual_rgb = np.lib.format.open_memmap(residual_npy, mode="w+", dtype=np.int16, shape=(n_total, h, w, 3))

    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open original video for metrics: {args.input}")

    container = av.open(str(encoded_path))
    stream = container.streams.video[0]
    stream.codec_context.options = {"flags2": "+export_mvs"}

    codec = RGBFeatureCodec()

    key_idx = []
    keyframes = []
    psnr_rows = []
    psnr_vals = []
    ssim_vals = []

    prev_ref = None
    max_abs = 0
    i = 0

    for frame in container.decode(stream):
        if i >= n_total:
            break

        decoded = frame.to_ndarray(format="rgb24")
        is_key = bool(frame.key_frame)
        mvs = frame.side_data.get("MOTION_VECTORS")

        pred, mgrid, mvalid = build_prediction_and_motion(decoded, prev_ref, is_key, mvs, args.block_size)
        pkt = codec.encode_features(i, is_key, decoded, pred, mgrid, mvalid)
        recon = codec.decode_features(pkt, pred)

        diff = np.abs(decoded.astype(np.int16) - recon.astype(np.int16))
        max_abs = max(max_abs, int(diff.max()))

        ok, orig_bgr = cap.read()
        if not ok:
            break
        orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)

        p = psnr(orig_rgb, recon)
        row = {"frame_idx": i, "psnr": p}
        psnr_rows.append(row)
        psnr_vals.append(p)

        if args.compute_ssim and skimage_ssim is not None:
            s = float(skimage_ssim(orig_rgb, recon, channel_axis=2, data_range=255))
            row["ssim"] = s
            ssim_vals.append(s)

        motion_vis = overlay_motion(decoded, mgrid, mvalid, args.block_size, is_key, args.arrow_stride_blocks)
        residual_vis = residual_to_vis(pkt.residual_rgb)

        cv2.putText(motion_vis, f"frame={i}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(residual_vis, f"frame={i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        motion_writer.write(motion_vis)
        residual_writer.write(residual_vis)
        recon_writer.write(cv2.cvtColor(recon, cv2.COLOR_RGB2BGR))

        frame_types[i] = 0 if is_key else 1
        motion_field[i] = pkt.motion_grid
        motion_valid[i] = pkt.motion_valid
        residual_rgb[i] = pkt.residual_rgb

        if is_key:
            key_idx.append(i)
            keyframes.append(pkt.keyframe_rgb.copy())

        prev_ref = decoded
        i += 1

    cap.release()
    container.close()
    motion_writer.release()
    residual_writer.release()
    recon_writer.release()

    n = i

    frame_types.flush()
    motion_field.flush()
    motion_valid.flush()
    residual_rgb.flush()

    # Trim .npy tensors to actual decoded count if early termination occurred.
    if n != n_total:
        frame_types_small = np.asarray(frame_types[:n])
        motion_field_small = np.asarray(motion_field[:n])
        motion_valid_small = np.asarray(motion_valid[:n])
        residual_small = np.asarray(residual_rgb[:n])

        np.save(frame_types_npy, frame_types_small)
        np.save(motion_field_npy, motion_field_small)
        np.save(motion_valid_npy, motion_valid_small)
        np.save(residual_npy, residual_small)

    keyframe_indices_npy = tensor_dir / "keyframe_indices.npy"
    keyframes_npy = tensor_dir / "keyframes_rgb.npy"
    np.save(keyframe_indices_npy, np.array(key_idx, dtype=np.int32))
    if keyframes:
        np.save(keyframes_npy, np.stack(keyframes, axis=0).astype(np.uint8))
    else:
        np.save(keyframes_npy, np.empty((0, h, w, 3), dtype=np.uint8))

    write_npz_from_npy(
        out_dir / "decomposition_tensors.npz",
        {
            "frame_types": frame_types_npy,
            "keyframe_indices": keyframe_indices_npy,
            "keyframes_rgb": keyframes_npy,
            "motion_field": motion_field_npy,
            "motion_valid": motion_valid_npy,
            "residual_rgb": residual_npy,
        },
    )

    metrics = {
        "num_frames": n,
        "psnr_per_frame": psnr_rows,
        "psnr_avg": float(np.mean(psnr_vals)) if psnr_vals else None,
        "psnr_min": float(np.min(psnr_vals)) if psnr_vals else None,
        "psnr_max": float(np.max(psnr_vals)) if psnr_vals else None,
        "decoder_recon_max_abs_diff": int(max_abs),
        "input_video": str(args.input),
        "encoded_video": str(encoded_path),
        "x264_settings": X264_SETTINGS,
        "ssim_enabled": bool(args.compute_ssim and skimage_ssim is not None),
        "ssim_avg": float(np.mean(ssim_vals)) if ssim_vals else None,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        json.dumps(
            {
                "frames": n,
                "decoder_recon_max_abs_diff": int(max_abs),
                "psnr_avg": metrics["psnr_avg"],
                "ssim_avg": metrics["ssim_avg"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

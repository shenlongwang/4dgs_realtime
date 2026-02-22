#!/usr/bin/env python3
import argparse
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from plyfile import PlyData

from pipeline_utils import StageTimer, ensure_dir, load_json, mark_stage_done, save_json, setup_logging

C0 = 0.28209479177387814  # SH constant used by common 3DGS exporters.


def _camera_centers(cameras: List[Dict]) -> np.ndarray:
    centers = []
    for c in cameras:
        c2w = np.array(c["c2w"], dtype=np.float64)
        centers.append(c2w[:3, 3])
    return np.stack(centers, axis=0)


def _infer_scale_m_per_unit(cameras: List[Dict], assumed_neighbor_baseline_m: float) -> Tuple[float, Dict]:
    centers = _camera_centers(cameras)
    n = centers.shape[0]
    if n < 2:
        return 1.0, {"reason": "single_camera", "assumed_neighbor_baseline_m": assumed_neighbor_baseline_m}

    dists = np.linalg.norm(centers[None, ...] - centers[:, None, :], axis=-1)
    dists[dists < 1e-9] = np.inf
    nearest = np.min(dists, axis=1)
    median_nn = float(np.median(nearest[np.isfinite(nearest)]))
    if median_nn <= 1e-9:
        return 1.0, {"reason": "degenerate_camera_centers", "assumed_neighbor_baseline_m": assumed_neighbor_baseline_m}

    scale = float(assumed_neighbor_baseline_m / median_nn)
    return scale, {
        "reason": "median_nearest_camera_center_distance",
        "assumed_neighbor_baseline_m": assumed_neighbor_baseline_m,
        "median_neighbor_distance_dataset_units": median_nn,
        "scale_m_per_unit": scale,
    }


def _load_frame(path: Path) -> np.ndarray:
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read frame: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _sample_pixels(h: int, w: int, stride: int) -> np.ndarray:
    ys = np.arange(0, h, stride, dtype=np.int32)
    xs = np.arange(0, w, stride, dtype=np.int32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([yy.reshape(-1), xx.reshape(-1)], axis=1)


def _backproject_constant_depth(
    pixels_yx: np.ndarray,
    rgb: np.ndarray,
    cam: Dict,
    depth_m: float,
    scale_m_per_unit: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = pixels_yx[:, 0].astype(np.float64)
    x = pixels_yx[:, 1].astype(np.float64)
    colors = rgb[pixels_yx[:, 0], pixels_yx[:, 1]].astype(np.uint8)

    k = np.array(cam["K"], dtype=np.float64)
    fx = k[0, 0]
    fy = k[1, 1]
    cx = k[0, 2]
    cy = k[1, 2]

    z_units = depth_m / max(scale_m_per_unit, 1e-12)
    x_cam = (x - cx) / fx * z_units
    y_cam = (y - cy) / fy * z_units
    cam_pts = np.stack([x_cam, y_cam, np.full_like(x_cam, z_units), np.ones_like(x_cam)], axis=1)

    c2w = np.array(cam["c2w"], dtype=np.float64)
    world_units = (c2w @ cam_pts.T).T[:, :3]
    world_m = world_units * scale_m_per_unit

    sigma_m = np.full((world_m.shape[0],), depth_m / max(fx, 1.0) * 1.5, dtype=np.float32)
    return world_m.astype(np.float32), colors, sigma_m


def _run_baseline(
    frame_paths: List[Path],
    gauss_dir: Path,
    src_cam: Dict,
    depth_m: float,
    scale_m_per_unit: float,
    pixel_stride: int,
    keyframe_interval: int,
    delta_rgb_threshold: float,
    overwrite: bool,
) -> List[Dict]:
    if overwrite:
        for p in gauss_dir.glob("*.npz"):
            p.unlink()

    packets = []
    prev_colors = None

    for i, fp in enumerate(frame_paths):
        out_packet = gauss_dir / f"frame_{i:06d}.npz"
        if out_packet.exists() and not overwrite:
            packets.append({"frame": i, "path": str(out_packet), "status": "skipped_existing"})
            continue

        rgb = _load_frame(fp)
        h, w = rgb.shape[:2]
        pix = _sample_pixels(h, w, pixel_stride)
        xyz_m, colors, sigma_m = _backproject_constant_depth(
            pix,
            rgb,
            src_cam,
            depth_m=depth_m,
            scale_m_per_unit=scale_m_per_unit,
        )

        is_keyframe = (i % max(1, keyframe_interval) == 0) or prev_colors is None
        packet_type = "keyframe"

        if not is_keyframe and prev_colors is not None:
            diff = np.mean(np.abs(colors.astype(np.float32) - prev_colors.astype(np.float32)), axis=1)
            update_mask = diff >= float(delta_rgb_threshold)
            update_idx = np.nonzero(update_mask)[0].astype(np.int32)
            packet_type = "update"

            np.savez_compressed(
                out_packet,
                packet_type=packet_type,
                frame_idx=np.int32(i),
                source_camera_id=np.bytes_(src_cam["camera_id"]),
                depth_m=np.float32(depth_m),
                scale_m_per_unit=np.float32(scale_m_per_unit),
                keyframe_interval=np.int32(keyframe_interval),
                update_idx=update_idx,
                update_rgb=colors[update_idx],
            )
            prev_colors = colors.copy()
            packets.append(
                {
                    "frame": i,
                    "path": str(out_packet),
                    "type": packet_type,
                    "num_updates": int(update_idx.shape[0]),
                }
            )
            continue

        np.savez_compressed(
            out_packet,
            packet_type=packet_type,
            frame_idx=np.int32(i),
            source_camera_id=np.bytes_(src_cam["camera_id"]),
            depth_m=np.float32(depth_m),
            scale_m_per_unit=np.float32(scale_m_per_unit),
            keyframe_interval=np.int32(keyframe_interval),
            xyz_m=xyz_m,
            rgb=colors,
            sigma_m=sigma_m,
        )

        prev_colors = colors
        packets.append(
            {
                "frame": i,
                "path": str(out_packet),
                "type": packet_type,
                "num_gaussians": int(xyz_m.shape[0]),
            }
        )

    return packets


def _fdc_to_rgb_uint8(fdc: np.ndarray) -> np.ndarray:
    rgb = np.clip(fdc * C0 + 0.5, 0.0, 1.0)
    return (rgb * 255.0 + 0.5).astype(np.uint8)


def _read_ply_matrix_or_default(
    ply: PlyData, element: str, field: str, shape: Tuple[int, int], default: np.ndarray
) -> np.ndarray:
    if element not in [e.name for e in ply.elements]:
        return default.astype(np.float32)
    arr = np.asarray(ply[element][field], dtype=np.float32)
    if arr.size != shape[0] * shape[1]:
        return default.astype(np.float32)
    return arr.reshape(shape).astype(np.float32)


def _read_ply_image_size_or_default(
    ply: PlyData, default_w: int, default_h: int
) -> Tuple[int, int]:
    if "image_size" not in [e.name for e in ply.elements]:
        return default_w, default_h
    arr = np.asarray(ply["image_size"]["image_size"]).astype(np.int64)
    if arr.size < 2:
        return default_w, default_h
    return int(arr[0]), int(arr[1])


def _convert_sharp_ply_to_packet(
    ply_path: Path,
    out_packet: Path,
    frame_idx: int,
    source_camera_id: str,
    max_gaussians: int,
    seed: int,
) -> Dict:
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"].data

    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    fdc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32)
    rgb = _fdc_to_rgb_uint8(fdc)

    if "scale_0" in v.dtype.names:
        s0 = np.exp(v["scale_0"].astype(np.float32))
        s1 = np.exp(v["scale_1"].astype(np.float32))
        s2 = np.exp(v["scale_2"].astype(np.float32))
        sigma_m = ((s0 + s1 + s2) / 3.0).astype(np.float32)
    else:
        sigma_m = np.full((xyz.shape[0],), 0.01, dtype=np.float32)

    n = xyz.shape[0]
    if max_gaussians > 0 and n > max_gaussians:
        rng = np.random.default_rng(seed + frame_idx)
        idx = np.sort(rng.choice(n, size=max_gaussians, replace=False))
        xyz = xyz[idx]
        rgb = rgb[idx]
        sigma_m = sigma_m[idx]

    intrinsic = _read_ply_matrix_or_default(
        ply=ply,
        element="intrinsic",
        field="intrinsic",
        shape=(3, 3),
        default=np.array([[512.0, 0.0, 320.0], [0.0, 512.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32),
    )
    extrinsic = _read_ply_matrix_or_default(
        ply=ply,
        element="extrinsic",
        field="extrinsic",
        shape=(4, 4),
        default=np.eye(4, dtype=np.float32),
    )
    c2w = np.linalg.inv(extrinsic).astype(np.float32)
    image_w, image_h = _read_ply_image_size_or_default(ply, default_w=640, default_h=480)

    np.savez_compressed(
        out_packet,
        packet_type="keyframe",
        frame_idx=np.int32(frame_idx),
        source_camera_id=np.bytes_(source_camera_id),
        xyz_m=xyz,
        rgb=rgb,
        sigma_m=sigma_m,
        intrinsic_3x3=intrinsic,
        c2w_4x4=c2w,
        image_size_wh=np.array([image_w, image_h], dtype=np.int32),
    )

    return {
        "frame": frame_idx,
        "path": str(out_packet),
        "type": "keyframe",
        "num_gaussians": int(xyz.shape[0]),
        "from_ply": str(ply_path),
    }


def _run_sharp_predict(
    sharp_exec: str,
    input_dir: Path,
    output_dir: Path,
    device: str,
    checkpoint_path: Optional[str],
) -> None:
    cmd = [sharp_exec, "predict", "-i", str(input_dir), "-o", str(output_dir), "--device", device]
    if checkpoint_path:
        cmd.extend(["-c", checkpoint_path])

    logging.info("Running SHARP: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run(
    processed_root: Path,
    sequence: str,
    output_root: Path,
    source_camera_id: str,
    pixel_stride: int,
    depth_mode: str,
    default_depth_m: float,
    keyframe_interval: int,
    delta_rgb_threshold: float,
    assumed_neighbor_baseline_m: float,
    max_frames: Optional[int],
    overwrite: bool,
    backend: str,
    sharp_exec: str,
    sharp_device: str,
    sharp_checkpoint: Optional[str],
    sharp_max_gaussians: int,
    seed: int,
) -> Dict:
    seq_dir = processed_root / sequence
    frames_dir = seq_dir / "frames" / source_camera_id
    camera_json = seq_dir / "cameras.json"

    if not frames_dir.exists():
        raise FileNotFoundError(f"Missing extracted frames dir: {frames_dir}")
    if not camera_json.exists():
        raise FileNotFoundError(f"Missing camera json: {camera_json}")

    meta = load_json(camera_json)
    cameras = meta["cameras"]
    cam_map = {c["camera_id"]: c for c in cameras}
    if source_camera_id not in cam_map:
        raise ValueError(f"source_camera_id={source_camera_id} not in cameras")
    src_cam = cam_map[source_camera_id]

    pb_path = Path(meta["pose_source"])
    poses_bounds = np.load(pb_path)
    src_idx = src_cam["index"]
    near, far = poses_bounds[src_idx, -2:].tolist()

    scale_m_per_unit, scale_info = _infer_scale_m_per_unit(cameras, assumed_neighbor_baseline_m)

    if depth_mode == "bounds_mid":
        depth_m = float(0.5 * (near + far) * scale_m_per_unit)
        depth_source = "0.5*(near+far) from poses_bounds, then scaled"
    else:
        depth_m = float(default_depth_m)
        depth_source = "constant_default_depth_m"

    frame_paths = sorted(frames_dir.glob("*.png"))
    if max_frames is not None:
        frame_paths = frame_paths[:max_frames]

    out_seq = output_root / sequence
    gauss_dir = out_seq / "gaussians"
    ensure_dir(gauss_dir)

    if backend == "baseline":
        packets = _run_baseline(
            frame_paths=frame_paths,
            gauss_dir=gauss_dir,
            src_cam=src_cam,
            depth_m=depth_m,
            scale_m_per_unit=scale_m_per_unit,
            pixel_stride=pixel_stride,
            keyframe_interval=keyframe_interval,
            delta_rgb_threshold=delta_rgb_threshold,
            overwrite=overwrite,
        )
    elif backend == "sharp":
        sharp_in = out_seq / "sharp_input_images"
        sharp_out = out_seq / "sharp_raw"
        ensure_dir(sharp_in)
        ensure_dir(sharp_out)

        if overwrite:
            for p in sharp_in.glob("*.png"):
                p.unlink()
            for p in sharp_out.glob("*.ply"):
                p.unlink()
            for p in gauss_dir.glob("*.npz"):
                p.unlink()

        for i, src in enumerate(frame_paths):
            dst = sharp_in / f"frame_{i:06d}.png"
            if dst.exists() and not overwrite:
                continue
            shutil.copy2(src, dst)

        expected_ply = [sharp_out / f"frame_{i:06d}.ply" for i in range(len(frame_paths))]
        if overwrite or not all(p.exists() for p in expected_ply):
            _run_sharp_predict(
                sharp_exec=sharp_exec,
                input_dir=sharp_in,
                output_dir=sharp_out,
                device=sharp_device,
                checkpoint_path=sharp_checkpoint,
            )

        packets = []
        for i in range(len(frame_paths)):
            ply_path = sharp_out / f"frame_{i:06d}.ply"
            if not ply_path.exists():
                raise FileNotFoundError(f"Expected SHARP output missing: {ply_path}")
            out_packet = gauss_dir / f"frame_{i:06d}.npz"
            if out_packet.exists() and not overwrite:
                packets.append({"frame": i, "path": str(out_packet), "status": "skipped_existing"})
                continue
            packet_meta = _convert_sharp_ply_to_packet(
                ply_path=ply_path,
                out_packet=out_packet,
                frame_idx=i,
                source_camera_id=source_camera_id,
                max_gaussians=sharp_max_gaussians,
                seed=seed,
            )
            packets.append(packet_meta)
    else:
        raise ValueError(f"Unknown backend={backend}")

    out_meta = {
        "sequence": sequence,
        "source_camera_id": source_camera_id,
        "gaussian_packets_dir": str(gauss_dir),
        "frame_count": len(frame_paths),
        "pixel_stride": int(pixel_stride),
        "depth_mode": depth_mode,
        "depth_m": float(depth_m),
        "depth_source": depth_source,
        "scale_alignment": {
            "description": "Best-effort scale alignment from camera baseline. Ambiguous without metric calibration.",
            **scale_info,
        },
        "backend": backend,
        "sharp": {
            "exec": sharp_exec,
            "device": sharp_device,
            "checkpoint": sharp_checkpoint,
            "max_gaussians": int(sharp_max_gaussians),
            "seed": int(seed),
            "notes": "SHARP predicts independent per-frame 3DGS from monocular images. Temporal reuse not provided in upstream CLI.",
        },
        "temporal_reuse": {
            "enabled": backend == "baseline" and keyframe_interval > 1,
            "keyframe_interval": int(keyframe_interval),
            "delta_rgb_threshold": float(delta_rgb_threshold),
            "note": "For SHARP backend, this is currently independent per-frame inference.",
        },
        "packets": packets,
    }
    save_json(out_seq / "sharp_run.json", out_meta)
    return out_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SHARP/baseline to produce per-frame Gaussian packets.")
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--processed-root", default="processed")
    parser.add_argument("--output-root", default="artifacts")
    parser.add_argument("--source-camera-id", default="cam00")
    parser.add_argument("--pixel-stride", type=int, default=8)
    parser.add_argument("--depth-mode", choices=["bounds_mid", "constant"], default="bounds_mid")
    parser.add_argument("--default-depth-m", type=float, default=2.0)
    parser.add_argument("--keyframe-interval", type=int, default=1)
    parser.add_argument("--delta-rgb-threshold", type=float, default=3.0)
    parser.add_argument("--assumed-neighbor-baseline-m", type=float, default=0.08)
    parser.add_argument("--max-frames", type=int, default=None)

    parser.add_argument("--backend", choices=["sharp", "baseline"], default="sharp")
    parser.add_argument("--sharp-exec", default="/home/slwang/anaconda3/envs/diffusion_renderer/bin/sharp")
    parser.add_argument("--sharp-device", choices=["cpu", "cuda", "mps", "default"], default="cuda")
    parser.add_argument("--sharp-checkpoint", default=None)
    parser.add_argument("--sharp-max-gaussians", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)

    marker = Path(args.output_root) / args.sequence / ".sharp_done.json"
    if marker.exists() and not args.overwrite:
        logging.info("SHARP marker found: %s", marker)
        return

    with StageTimer("run_sharp") as t:
        meta = run(
            processed_root=Path(args.processed_root),
            sequence=args.sequence,
            output_root=Path(args.output_root),
            source_camera_id=args.source_camera_id,
            pixel_stride=args.pixel_stride,
            depth_mode=args.depth_mode,
            default_depth_m=args.default_depth_m,
            keyframe_interval=args.keyframe_interval,
            delta_rgb_threshold=args.delta_rgb_threshold,
            assumed_neighbor_baseline_m=args.assumed_neighbor_baseline_m,
            max_frames=args.max_frames,
            overwrite=args.overwrite,
            backend=args.backend,
            sharp_exec=args.sharp_exec,
            sharp_device=args.sharp_device,
            sharp_checkpoint=args.sharp_checkpoint,
            sharp_max_gaussians=args.sharp_max_gaussians,
            seed=args.seed,
        )
    meta["seconds"] = t.seconds
    mark_stage_done(marker, meta)
    logging.info("run_sharp stage done in %.3fs", t.seconds)


if __name__ == "__main__":
    main()

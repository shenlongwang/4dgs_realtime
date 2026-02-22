#!/usr/bin/env python3
import argparse
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from pipeline_utils import StageTimer, ensure_dir, load_json, mark_stage_done, save_json, setup_logging, write_video_from_frames


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def _make_pose(c2w_ref: np.ndarray, t_xyz_m: Tuple[float, float, float], r_xyz_deg: Tuple[float, float, float]) -> np.ndarray:
    # Convention: local/body perturbation (camera frame), then compose with reference c2w.
    rx, ry, rz = [math.radians(v) for v in r_xyz_deg]
    r_local = _rot_z(rz) @ _rot_y(ry) @ _rot_x(rx)
    t_local = np.array(t_xyz_m, dtype=np.float64)

    delta = np.eye(4, dtype=np.float64)
    delta[:3, :3] = r_local
    delta[:3, 3] = t_local
    return c2w_ref @ delta


def _default_perturbations() -> List[Dict]:
    p = []
    p.append({"name": "identity", "t_m": [0.0, 0.0, 0.0], "r_deg": [0.0, 0.0, 0.0]})
    for axis, val in [("x", -0.25), ("x", 0.25), ("y", -0.25), ("y", 0.25), ("z", -0.25), ("z", 0.25)]:
        t = [0.0, 0.0, 0.0]
        t[{"x": 0, "y": 1, "z": 2}[axis]] = val
        p.append({"name": f"trans_{axis}_{val:+.2f}m", "t_m": t, "r_deg": [0.0, 0.0, 0.0]})
    for axis, val in [("x", -5.0), ("x", 5.0), ("y", -5.0), ("y", 5.0), ("z", -5.0), ("z", 5.0)]:
        r = [0.0, 0.0, 0.0]
        r[{"x": 0, "y": 1, "z": 2}[axis]] = val
        p.append({"name": f"rot_{axis}_{val:+.1f}deg", "t_m": [0.0, 0.0, 0.0], "r_deg": r})
    return p


def _project(world_xyz_m: np.ndarray, w2c_m: np.ndarray, k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = world_xyz_m.shape[0]
    xyz1 = np.concatenate([world_xyz_m, np.ones((n, 1), dtype=np.float64)], axis=1)
    cam = (w2c_m @ xyz1.T).T[:, :3]
    z = cam[:, 2]
    valid = z > 1e-6
    cam = cam[valid]
    z = z[valid]
    uv = (k @ cam.T).T
    uv = uv[:, :2] / z[:, None]
    return uv, z


def _render_point_splat(
    world_xyz_m: np.ndarray,
    rgb: np.ndarray,
    c2w_target_m: np.ndarray,
    k: np.ndarray,
    h: int,
    w: int,
) -> np.ndarray:
    w2c = np.linalg.inv(c2w_target_m)
    uv, z = _project(world_xyz_m.astype(np.float64), w2c.astype(np.float64), k.astype(np.float64))
    if uv.shape[0] == 0:
        return np.zeros((h, w, 3), dtype=np.uint8)

    u = np.round(uv[:, 0]).astype(np.int32)
    v = np.round(uv[:, 1]).astype(np.int32)

    inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not np.any(inb):
        return np.zeros((h, w, 3), dtype=np.uint8)

    u = u[inb]
    v = v[inb]
    z = z[inb]
    rgbv = rgb[inb]

    idx = v * w + u
    order = np.lexsort((z, idx))
    idx_sorted = idx[order]
    keep = np.r_[True, idx_sorted[1:] != idx_sorted[:-1]]
    sel = order[keep]

    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[v[sel], u[sel]] = rgbv[sel]
    return out


def _try_build_sharp_renderer():
    try:
        import torch
        from sharp.utils.gsplat import GSplatRenderer
        from sharp.utils.gaussians import load_ply

        if not torch.cuda.is_available():
            return None
        return {"torch": torch, "GSplatRenderer": GSplatRenderer, "load_ply": load_ply}
    except Exception:
        return None


def _render_sharp_ply(
    sharp_mods: Dict,
    ply_path: Path,
    c2w_target: np.ndarray,
) -> np.ndarray:
    torch = sharp_mods["torch"]
    GSplatRenderer = sharp_mods["GSplatRenderer"]
    load_ply = sharp_mods["load_ply"]

    gaussians, metadata = load_ply(ply_path)
    width, height = metadata.resolution_px
    f_px = float(metadata.focal_length_px)

    intrinsics = torch.tensor(
        [
            [f_px, 0, (width - 1) / 2.0, 0],
            [0, f_px, (height - 1) / 2.0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        device=torch.device("cuda"),
        dtype=torch.float32,
    )[None]
    extrinsics = torch.tensor(
        np.linalg.inv(c2w_target),
        device=torch.device("cuda"),
        dtype=torch.float32,
    )[None]

    renderer = GSplatRenderer(color_space=metadata.color_space)
    with torch.no_grad():
        out = renderer(
            gaussians.to(torch.device("cuda")),
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            image_width=width,
            image_height=height,
        )
    color = (out.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0).to(torch.uint8).cpu().numpy()
    return color


def _load_packet(packet_path: Path) -> Dict[str, np.ndarray]:
    data = np.load(packet_path, allow_pickle=False)
    out = {k: data[k] for k in data.files}
    data.close()
    return out


def _decode_packet_type(value) -> str:
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def run(
    sequence: str,
    processed_root: Path,
    artifacts_root: Path,
    output_root: Path,
    source_camera_id: str,
    fixed_camera_id: Optional[str],
    fps: int,
    max_frames: Optional[int],
    overwrite: bool,
) -> Dict:
    cameras = load_json(processed_root / sequence / "cameras.json")
    cam_map = {c["camera_id"]: c for c in cameras["cameras"]}
    if source_camera_id not in cam_map:
        raise ValueError(f"source_camera_id {source_camera_id} not found")

    if fixed_camera_id is None:
        fixed_camera_id = "cam00" if "cam00" in cam_map else cameras["cameras"][0]["camera_id"]
    if fixed_camera_id not in cam_map:
        raise ValueError(f"fixed_camera_id {fixed_camera_id} not found")

    src_cam = cam_map[source_camera_id]
    fixed_cam = cam_map[fixed_camera_id]
    sharp_run_meta_path = artifacts_root / sequence / "sharp_run.json"
    sharp_meta = load_json(sharp_run_meta_path) if sharp_run_meta_path.exists() else {}
    sharp_mods = _try_build_sharp_renderer()
    use_sharp_renderer = bool(sharp_meta.get("backend") == "sharp" and sharp_mods is not None)

    k_fixed_default = np.array(fixed_cam["K"], dtype=np.float64)
    c2w_fixed_default = np.array(fixed_cam["c2w"], dtype=np.float64)
    h_default = int(fixed_cam["height"])
    w_default = int(fixed_cam["width"])

    perturbations = _default_perturbations()

    packet_dir = artifacts_root / sequence / "gaussians"
    packet_paths = sorted(packet_dir.glob("frame_*.npz"))
    if max_frames is not None:
        packet_paths = packet_paths[:max_frames]

    out_seq = output_root / sequence
    out_novel = out_seq / "A_novel"
    out_fixed = out_seq / "B_fixed"
    ensure_dir(out_novel)
    ensure_dir(out_fixed)

    for p in perturbations:
        ensure_dir(out_novel / p["name"])

    if overwrite:
        for p in out_seq.rglob("*.png"):
            p.unlink()

    frame_counts = {p["name"]: 0 for p in perturbations}
    fixed_count = 0

    current_xyz = None
    current_rgb = None

    for frame_idx, pp in enumerate(packet_paths):
        packet = _load_packet(pp)
        ptype = _decode_packet_type(packet["packet_type"]) if "packet_type" in packet else "keyframe"

        if ptype == "keyframe":
            current_xyz = packet["xyz_m"].astype(np.float32)
            current_rgb = packet["rgb"].astype(np.uint8)
        elif ptype == "update":
            if current_xyz is None or current_rgb is None:
                raise RuntimeError(f"Update packet encountered before keyframe: {pp}")
            idx = packet["update_idx"].astype(np.int64)
            rgb = packet["update_rgb"].astype(np.uint8)
            current_rgb[idx] = rgb
        else:
            raise RuntimeError(f"Unknown packet_type={ptype} in {pp}")

        if current_xyz is None or current_rgb is None:
            continue

        k_fixed = (
            packet["intrinsic_3x3"].astype(np.float64)
            if "intrinsic_3x3" in packet
            else k_fixed_default
        )
        c2w_fixed = (
            packet["c2w_4x4"].astype(np.float64)
            if "c2w_4x4" in packet
            else c2w_fixed_default
        )
        if "image_size_wh" in packet:
            wh = packet["image_size_wh"].astype(np.int64).reshape(-1)
            w = int(wh[0])
            h = int(wh[1])
        else:
            w = w_default
            h = h_default

        pert_poses = {
            p["name"]: _make_pose(c2w_fixed, tuple(p["t_m"]), tuple(p["r_deg"])) for p in perturbations
        }
        ply_path = artifacts_root / sequence / "sharp_raw" / f"frame_{frame_idx:06d}.ply"

        fixed_png = out_fixed / f"frame_{frame_idx:06d}.png"
        if not fixed_png.exists() or overwrite:
            if use_sharp_renderer and ply_path.exists():
                img_fixed = _render_sharp_ply(sharp_mods, ply_path, c2w_fixed)
            else:
                img_fixed = _render_point_splat(current_xyz, current_rgb, c2w_fixed, k_fixed, h, w)
            cv2.imwrite(str(fixed_png), cv2.cvtColor(img_fixed, cv2.COLOR_RGB2BGR))
        fixed_count += 1

        for p in perturbations:
            name = p["name"]
            out_png = out_novel / name / f"frame_{frame_idx:06d}.png"
            if out_png.exists() and not overwrite:
                frame_counts[name] += 1
                continue
            if use_sharp_renderer and ply_path.exists():
                img = _render_sharp_ply(sharp_mods, ply_path, pert_poses[name])
            else:
                img = _render_point_splat(current_xyz, current_rgb, pert_poses[name], k_fixed, h, w)
            cv2.imwrite(str(out_png), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            frame_counts[name] += 1

    videos = []
    fixed_frames = sorted(out_fixed.glob("frame_*.png"))
    if fixed_frames:
        fixed_mp4 = out_fixed / "fixed_view.mp4"
        if overwrite or not fixed_mp4.exists():
            write_video_from_frames(fixed_frames, fixed_mp4, fps=fps)
        videos.append(str(fixed_mp4))

    for p in perturbations:
        name = p["name"]
        pframes = sorted((out_novel / name).glob("frame_*.png"))
        if not pframes:
            continue
        out_mp4 = out_novel / f"{name}.mp4"
        if overwrite or not out_mp4.exists():
            write_video_from_frames(pframes, out_mp4, fps=fps)
        videos.append(str(out_mp4))

    meta = {
        "sequence": sequence,
        "source_camera_id": source_camera_id,
        "fixed_camera_id": fixed_camera_id,
        "fixed_view_convention": "Uses held-out cam00 when available; otherwise first camera index.",
        "perturbation_convention": {
            "type": "local_camera_frame",
            "translation_m": "Applied in camera x/y/z axes as c2w_ref @ delta(t,r)",
            "rotation_deg": "Euler XYZ (applied as Rz*Ry*Rx in local camera frame)",
            "target_ranges": {"translation": "+/-0.25m", "rotation": "+/-5deg"},
        },
        "perturbations": perturbations,
        "frame_count": len(packet_paths),
        "output_fixed_dir": str(out_fixed),
        "output_novel_dir": str(out_novel),
        "videos": videos,
        "renderer_backend": "sharp_gsplat" if use_sharp_renderer else "point_splat_fallback",
    }
    save_json(out_seq / "render_meta.json", meta)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Render novel and fixed views from Gaussian packets.")
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--processed-root", default="processed")
    parser.add_argument("--artifacts-root", default="artifacts")
    parser.add_argument("--output-root", default="renders")
    parser.add_argument("--source-camera-id", default="cam00")
    parser.add_argument("--fixed-camera-id", default=None)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)

    marker = Path(args.output_root) / args.sequence / ".render_done.json"
    if marker.exists() and not args.overwrite:
        logging.info("Render marker found: %s", marker)
        return

    with StageTimer("render_views") as t:
        meta = run(
            sequence=args.sequence,
            processed_root=Path(args.processed_root),
            artifacts_root=Path(args.artifacts_root),
            output_root=Path(args.output_root),
            source_camera_id=args.source_camera_id,
            fixed_camera_id=args.fixed_camera_id,
            fps=args.fps,
            max_frames=args.max_frames,
            overwrite=args.overwrite,
        )
    meta["seconds"] = t.seconds
    mark_stage_done(marker, meta)
    logging.info("render_views stage done in %.3fs", t.seconds)


if __name__ == "__main__":
    main()

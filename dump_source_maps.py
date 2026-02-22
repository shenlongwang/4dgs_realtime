#!/usr/bin/env python3
import argparse
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from plyfile import PlyData

from pipeline_utils import StageTimer, ensure_dir, mark_stage_done, save_json, setup_logging, write_video_from_frames

C0 = 0.28209479177387814


def _fdc_to_rgb_uint8(fdc: np.ndarray) -> np.ndarray:
    rgb = np.clip(fdc * C0 + 0.5, 0.0, 1.0)
    return (rgb * 255.0 + 0.5).astype(np.uint8)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _quat_rotate_z_to_vec(q: np.ndarray) -> np.ndarray:
    # q=(w,x,y,z) from rot_0..rot_3
    w = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    n = np.sqrt(w * w + x * x + y * y + z * z) + 1e-12
    w = w / n
    x = x / n
    y = y / n
    z = z / n

    # Rotate canonical forward vector (0,0,1)
    vx = 2.0 * (x * z + w * y)
    vy = 2.0 * (y * z - w * x)
    vz = 1.0 - 2.0 * (x * x + y * y)
    v = np.stack([vx, vy, vz], axis=1)
    nn = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    return (v / nn).astype(np.float32)


def _robust_minmax(vals: np.ndarray, q_lo: float = 0.01, q_hi: float = 0.99) -> Tuple[np.ndarray, np.ndarray]:
    lo = np.quantile(vals, q_lo, axis=0)
    hi = np.quantile(vals, q_hi, axis=0)
    hi = np.maximum(hi, lo + 1e-6)
    return lo, hi


def _to_uint8_rgb(vals: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    x = (vals - lo[None, :]) / (hi[None, :] - lo[None, :])
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0 + 0.5).astype(np.uint8)


def _to_uint8_gray(vals: np.ndarray, lo: float, hi: float) -> np.ndarray:
    x = (vals - lo) / max(hi - lo, 1e-6)
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0 + 0.5).astype(np.uint8)


def _colorize_depth(vals: np.ndarray, lo: float, hi: float) -> np.ndarray:
    x = (vals - lo) / max(hi - lo, 1e-6)
    x = np.clip(x, 0.0, 1.0)
    g = (x * 255.0 + 0.5).astype(np.uint8)
    cm = cv2.applyColorMap(g.reshape(-1, 1), cv2.COLORMAP_TURBO)
    return cm[:, 0, :]


def _load_ply_flat_arrays(ply_path: Path) -> Dict[str, np.ndarray]:
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"].data

    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    scales = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)
    scales = np.exp(scales)
    quat = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    rot_vec = _quat_rotate_z_to_vec(quat)

    fdc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32)
    sh_rgb = _fdc_to_rgb_uint8(fdc)
    opacity = _sigmoid(np.asarray(v["opacity"], dtype=np.float32))

    return {
        "xyz": xyz,
        "scales": scales,
        "rot_vec": rot_vec,
        "sh_rgb": sh_rgb,
        "opacity": opacity,
    }


def _reshape_layers(arr: np.ndarray, num_layers: int) -> np.ndarray:
    # Recover [L,H,W,C] from deterministic flattening.
    n = arr.shape[0]
    if n % num_layers != 0:
        raise RuntimeError(f"num_gaussians={n} is not divisible by num_layers={num_layers}")
    hw = n // num_layers
    side = int(round(math.sqrt(hw)))
    if side * side != hw:
        raise RuntimeError(f"Cannot infer square grid from hw={hw} (n={n}, layers={num_layers})")
    if arr.ndim == 1:
        return arr.reshape(num_layers, side, side)
    return arr.reshape(num_layers, side, side, arr.shape[1])


def _stack_layer_pair(layered: np.ndarray) -> np.ndarray:
    # layered shape [2, H, W, C]
    return np.concatenate([layered[0], layered[1]], axis=1)


def _ensure_3ch(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return np.repeat(img[..., None], 3, axis=2)
    if img.shape[2] == 1:
        return np.repeat(img, 3, axis=2)
    return img


def _to_cwht(frame_hwc: np.ndarray) -> np.ndarray:
    if frame_hwc.ndim == 2:
        frame_hwc = frame_hwc[..., None]
    return np.transpose(frame_hwc, (2, 1, 0))


def run(
    sequence: str,
    artifacts_root: Path,
    output_root: Path,
    fps: int,
    max_frames: Optional[int],
    overwrite: bool,
    num_layers: int,
    dump_tensors: bool,
) -> Dict:
    sharp_raw = artifacts_root / sequence / "sharp_raw"
    sharp_in = artifacts_root / sequence / "sharp_input_images"
    if not sharp_raw.exists():
        raise FileNotFoundError(f"Missing SHARP raw folder: {sharp_raw}")
    if not sharp_in.exists():
        raise FileNotFoundError(f"Missing SHARP input images folder: {sharp_in}")

    ply_paths = sorted(sharp_raw.glob("frame_*.ply"))
    rgb_paths = sorted(sharp_in.glob("frame_*.png"))
    n = min(len(ply_paths), len(rgb_paths))
    if max_frames is not None:
        n = min(n, max_frames)
    if n == 0:
        raise RuntimeError("No SHARP ply/input frames found")
    ply_paths = ply_paths[:n]
    rgb_paths = rgb_paths[:n]

    loaded = [_load_ply_flat_arrays(p) for p in ply_paths]

    # Global normalization stats across frames/layers for stable videos.
    pos_all = np.concatenate([d["xyz"] for d in loaded], axis=0)
    scale_all = np.concatenate([d["scales"] for d in loaded], axis=0)
    opacity_all = np.concatenate([d["opacity"] for d in loaded], axis=0)
    depth_all = np.concatenate([d["xyz"][:, 2] for d in loaded], axis=0)

    pos_lo, pos_hi = _robust_minmax(pos_all)
    scl_lo, scl_hi = _robust_minmax(scale_all)
    opa_lo, opa_hi = float(np.quantile(opacity_all, 0.01)), float(np.quantile(opacity_all, 0.99))
    dep_lo, dep_hi = float(np.quantile(depth_all, 0.01)), float(np.quantile(depth_all, 0.99))

    out_seq = output_root / sequence / "source_maps_dense"
    map_names = ["position", "scale", "rotation", "sh_color", "opacity", "depth", "input_rgb"]
    for m in map_names:
        ensure_dir(out_seq / m)

    frame_pngs = {m: [] for m in map_names}
    per_frame = []

    tensor_dir = out_seq / "tensors"
    ensure_dir(tensor_dir)
    tensor_maps: Dict[str, np.memmap] = {}
    tensor_tmp_files: Dict[str, Path] = {}

    for i, d in enumerate(loaded):
        pos_vis = _to_uint8_rgb(d["xyz"], pos_lo, pos_hi)
        scl_vis = _to_uint8_rgb(d["scales"], scl_lo, scl_hi)
        rot_vis = ((d["rot_vec"] * 0.5 + 0.5).clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        sh_vis = d["sh_rgb"]
        opa_vis = _to_uint8_gray(d["opacity"], opa_lo, opa_hi)
        dep_vis = _colorize_depth(d["xyz"][:, 2], dep_lo, dep_hi)

        pos_l = _reshape_layers(pos_vis, num_layers=num_layers)
        scl_l = _reshape_layers(scl_vis, num_layers=num_layers)
        rot_l = _reshape_layers(rot_vis, num_layers=num_layers)
        sh_l = _reshape_layers(sh_vis, num_layers=num_layers)
        opa_l = _reshape_layers(opa_vis, num_layers=num_layers)
        dep_l = _reshape_layers(dep_vis, num_layers=num_layers)

        if pos_l.shape[0] != 2:
            raise RuntimeError(f"Expected exactly 2 layers for side-by-side dump, got {pos_l.shape[0]}")

        dense = {
            "position": _stack_layer_pair(pos_l),
            "scale": _stack_layer_pair(scl_l),
            "rotation": _stack_layer_pair(rot_l),
            "sh_color": _stack_layer_pair(sh_l),
            "opacity": _stack_layer_pair(opa_l[..., None]),
            "depth": _stack_layer_pair(dep_l),
        }

        rgb_in_bgr = cv2.imread(str(rgb_paths[i]), cv2.IMREAD_COLOR)
        if rgb_in_bgr is None:
            raise RuntimeError(f"Failed to read input rgb frame: {rgb_paths[i]}")
        dense["input_rgb"] = cv2.cvtColor(rgb_in_bgr, cv2.COLOR_BGR2RGB)

        for name, img in dense.items():
            img3 = _ensure_3ch(img)
            out_png = out_seq / name / f"frame_{i:06d}.png"
            if overwrite or not out_png.exists():
                cv2.imwrite(str(out_png), cv2.cvtColor(img3, cv2.COLOR_RGB2BGR))
            frame_pngs[name].append(out_png)

            if dump_tensors:
                cwht = _to_cwht(img)
                if name not in tensor_maps:
                    c, w, h = cwht.shape
                    tmp_path = tensor_dir / f".{name}_CWHT.tmp.dat"
                    if tmp_path.exists() and overwrite:
                        tmp_path.unlink()
                    mm = np.memmap(tmp_path, mode="w+", dtype=np.uint8, shape=(c, w, h, n))
                    tensor_maps[name] = mm
                    tensor_tmp_files[name] = tmp_path
                tensor_maps[name][:, :, :, i] = cwht

        per_frame.append(
            {
                "frame": i,
                "ply": str(ply_paths[i]),
                "input_rgb": str(rgb_paths[i]),
                "num_gaussians": int(d["xyz"].shape[0]),
                "num_layers": int(pos_l.shape[0]),
                "layer_height": int(pos_l.shape[1]),
                "layer_width": int(pos_l.shape[2]),
                "stacked_height": int(dense["position"].shape[0]),
                "stacked_width": int(dense["position"].shape[1]),
                "input_height": int(dense["input_rgb"].shape[0]),
                "input_width": int(dense["input_rgb"].shape[1]),
            }
        )

    videos = {}
    for name in map_names:
        out_mp4 = out_seq / f"{name}.mp4"
        if overwrite or not out_mp4.exists():
            write_video_from_frames(frame_pngs[name], out_mp4, fps=fps)
        videos[name] = str(out_mp4)

    tensor_paths = {}
    if dump_tensors:
        for name, mm in tensor_maps.items():
            npz_path = tensor_dir / f"{name}_CWHT_uint8.npz"
            np.savez_compressed(npz_path, tensor=mm, layout="C,W,H,T", dtype="uint8", modality=name)
            tensor_paths[name] = str(npz_path)
            tmp = tensor_tmp_files[name]
            del mm
            if tmp.exists():
                tmp.unlink()

    out = {
        "sequence": sequence,
        "format": "dense_layer_grid_side_by_side",
        "maps": map_names,
        "layer_layout": "left=layer0, right=layer1",
        "videos": videos,
        "tensor_npz": tensor_paths,
        "stats": {
            "position_lo": pos_lo.tolist(),
            "position_hi": pos_hi.tolist(),
            "scale_lo": scl_lo.tolist(),
            "scale_hi": scl_hi.tolist(),
            "opacity_lo": opa_lo,
            "opacity_hi": opa_hi,
            "depth_lo": dep_lo,
            "depth_hi": dep_hi,
        },
        "frames": per_frame,
    }
    save_json(out_seq / "source_maps_meta.json", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dump dense SHARP Gaussian maps by recovering the two layer grids and stacking left|right."
    )
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--artifacts-root", default="artifacts")
    parser.add_argument("--output-root", default="renders")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dump-tensors", action="store_true", default=True)
    parser.add_argument("--no-dump-tensors", dest="dump_tensors", action="store_false")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    marker = Path(args.output_root) / args.sequence / ".source_maps_done.json"
    if marker.exists() and not args.overwrite:
        logging.info("Source maps marker found: %s", marker)
        return

    with StageTimer("dump_source_maps") as t:
        meta = run(
            sequence=args.sequence,
            artifacts_root=Path(args.artifacts_root),
            output_root=Path(args.output_root),
            fps=args.fps,
            max_frames=args.max_frames,
            overwrite=args.overwrite,
            num_layers=args.num_layers,
            dump_tensors=args.dump_tensors,
        )
    meta["seconds"] = t.seconds
    mark_stage_done(marker, meta)
    logging.info("dump_source_maps stage done in %.3fs", t.seconds)


if __name__ == "__main__":
    main()

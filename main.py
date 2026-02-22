#!/usr/bin/env python3
import argparse
import logging
from pathlib import Path
from typing import Dict

import download
import dump_source_maps
import eval_psnr_ssim
import extract_frames
import render_views
import run_sharp
from pipeline_utils import StageTimer, save_json, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end feed-forward 4DGS baseline pipeline.")
    parser.add_argument("--sequence", required=True, help="Neural3DVideo sequence, e.g., coffee_martini")

    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--cache-dir", default="dataset/.cache")
    parser.add_argument("--processed-root", default="processed")
    parser.add_argument("--artifacts-root", default="artifacts")
    parser.add_argument("--renders-root", default="renders")
    parser.add_argument("--manifest-root", default="manifests")

    parser.add_argument("--release-tag", default=None)
    parser.add_argument("--extract-camera-ids", default=None)
    parser.add_argument("--source-camera-id", default="cam00")
    parser.add_argument("--fixed-camera-id", default=None)

    parser.add_argument("--pixel-stride", type=int, default=8)
    parser.add_argument("--depth-mode", choices=["bounds_mid", "constant"], default="bounds_mid")
    parser.add_argument("--default-depth-m", type=float, default=2.0)
    parser.add_argument("--keyframe-interval", type=int, default=1)
    parser.add_argument("--delta-rgb-threshold", type=float, default=3.0)
    parser.add_argument("--assumed-neighbor-baseline-m", type=float, default=0.08)
    parser.add_argument("--sharp-backend", choices=["sharp", "baseline"], default="sharp")
    parser.add_argument("--sharp-exec", default="/home/slwang/anaconda3/envs/diffusion_renderer/bin/sharp")
    parser.add_argument("--sharp-device", choices=["cpu", "cuda", "mps", "default"], default="cuda")
    parser.add_argument("--sharp-checkpoint", default=None)
    parser.add_argument("--sharp-max-gaussians", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--dump-source-maps", action="store_true", default=True)
    parser.add_argument("--no-dump-source-maps", dest="dump_source_maps", action="store_false")
    parser.add_argument("--dump-source-tensors", action="store_true", default=True)
    parser.add_argument("--no-dump-source-tensors", dest="dump_source_tensors", action="store_false")

    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)

    manifest: Dict = {
        "sequence": args.sequence,
        "config": vars(args),
        "stages": {},
    }

    with StageTimer("pipeline_total") as total_t:
        with StageTimer("download") as t:
            dl = download.run(
                sequence=args.sequence,
                dataset_root=Path(args.dataset_root),
                cache_dir=Path(args.cache_dir),
                release_tag=args.release_tag,
                overwrite=args.overwrite,
            )
        dl["seconds"] = t.seconds
        manifest["stages"]["download"] = dl

        with StageTimer("extract_frames") as t:
            ex = extract_frames.run(
                sequence_dir=Path(args.dataset_root) / args.sequence,
                output_root=Path(args.processed_root),
                camera_ids=args.extract_camera_ids,
                max_frames=args.max_frames,
                overwrite=args.overwrite,
            )
        ex["seconds"] = t.seconds
        manifest["stages"]["extract_frames"] = ex

        with StageTimer("run_sharp") as t:
            rs = run_sharp.run(
                processed_root=Path(args.processed_root),
                sequence=args.sequence,
                output_root=Path(args.artifacts_root),
                source_camera_id=args.source_camera_id,
                pixel_stride=args.pixel_stride,
                depth_mode=args.depth_mode,
                default_depth_m=args.default_depth_m,
                keyframe_interval=args.keyframe_interval,
                delta_rgb_threshold=args.delta_rgb_threshold,
                assumed_neighbor_baseline_m=args.assumed_neighbor_baseline_m,
                max_frames=args.max_frames,
                overwrite=args.overwrite,
                backend=args.sharp_backend,
                sharp_exec=args.sharp_exec,
                sharp_device=args.sharp_device,
                sharp_checkpoint=args.sharp_checkpoint,
                sharp_max_gaussians=args.sharp_max_gaussians,
                seed=args.seed,
            )
        rs["seconds"] = t.seconds
        manifest["stages"]["run_sharp"] = rs

        with StageTimer("render_views") as t:
            rv = render_views.run(
                sequence=args.sequence,
                processed_root=Path(args.processed_root),
                artifacts_root=Path(args.artifacts_root),
                output_root=Path(args.renders_root),
                source_camera_id=args.source_camera_id,
                fixed_camera_id=args.fixed_camera_id,
                fps=args.fps,
                max_frames=args.max_frames,
                overwrite=args.overwrite,
            )
        rv["seconds"] = t.seconds
        manifest["stages"]["render_views"] = rv

        with StageTimer("eval_psnr_ssim") as t:
            ev = eval_psnr_ssim.run(
                sequence=args.sequence,
                processed_root=Path(args.processed_root),
                renders_root=Path(args.renders_root),
                gt_camera_id=args.fixed_camera_id,
                max_frames=args.max_frames,
            )
        ev["seconds"] = t.seconds
        manifest["stages"]["eval_psnr_ssim"] = ev

        if args.dump_source_maps:
            with StageTimer("dump_source_maps") as t:
                ds = dump_source_maps.run(
                    sequence=args.sequence,
                    artifacts_root=Path(args.artifacts_root),
                    output_root=Path(args.renders_root),
                    fps=args.fps,
                    max_frames=args.max_frames,
                    overwrite=args.overwrite,
                    num_layers=2,
                    dump_tensors=args.dump_source_tensors,
                )
            ds["seconds"] = t.seconds
            manifest["stages"]["dump_source_maps"] = ds

    manifest["pipeline_total_seconds"] = total_t.seconds

    frames = int(manifest["stages"]["extract_frames"].get("frame_count", 0))
    if frames > 0:
        manifest["latency_estimate"] = {
            "reconstruction_avg_ms_per_frame": manifest["stages"]["run_sharp"]["seconds"] * 1000.0 / frames,
            "render_avg_ms_per_frame": manifest["stages"]["render_views"]["seconds"] * 1000.0 / frames,
            "targets": {
                "keyframe_under_s": 1.0,
                "avg_frame_under_ms": 50.0,
                "render_fps_over_2k": 100.0,
            },
            "note": "Baseline point-splat approximation; replace run_sharp backend with real SHARP inference for representative latency.",
        }

    out_manifest = Path(args.manifest_root) / f"{args.sequence}.json"
    save_json(out_manifest, manifest)
    logging.info("Pipeline complete. Manifest: %s", out_manifest)


if __name__ == "__main__":
    main()

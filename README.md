# gsplat_streaming

Diagnostic tooling for feed-forward video decomposition on top of H.264, intended as a stepping stone toward feed-forward 4DGS/GSplat streaming.

## Project layout
- `code/`: core Python tools (`decompose_h264.py`)
- `dataset/`: input videos (including `coffee_martini/cam00.mp4`)
- `outputs/`: generated artifacts (videos, tensors, metrics)
- `scripts/`: runnable entry scripts (`run_cam00.sh`)
- `utils/`: shared utility modules (placeholder)
- `third-party/`: third-party notes/placeholders
- `AGENT.md`: workflow assumptions and extension points

## Quick start (coffee_martini cam00)
```bash
bash scripts/run_cam00.sh
```

Or run directly:
```bash
python code/decompose_h264.py \
  --input dataset/coffee_martini/cam00.mp4 \
  --output-dir outputs/coffee_martini_cam00 \
  --compute-ssim
```
Use `--keep-tensor-tmp` if you want intermediate `.npy` tensor files retained; by default they are deleted after `.npz` packing.
Use `--encoder h264_nvenc` to switch from CPU x264 to NVIDIA NVENC.
Use `--encode-only` to benchmark pure encoding speed without decomposition.
Use `--warp-backend torch --torch-device cuda` to run motion-warp prediction on GPU via PyTorch.

## Fixed H.264 settings
The script supports two encoder modes:
- `--encoder libx264` (default):
- `-preset veryfast`
- `-crf 23`
- `-pix_fmt yuv420p`
- `-g 30 -keyint_min 30 -sc_threshold 0`
- `-bf 0 -refs 1`
- `-x264-params no-scenecut=1:open-gop=0:rc-lookahead=0:sync-lookahead=0`
- `--encoder h264_nvenc`:
- `-preset fast`
- `-rc constqp -qp 23`
- `-pix_fmt yuv420p`
- `-g 30 -keyint_min 30 -sc_threshold 0`
- `-bf 0 -refs 1`

These settings force a simple IP structure (no B-frames) so temporal prediction is unambiguous for diagnostics.

## How motion vectors and residual are extracted
- Motion vectors are read from decoder side data using PyAV with `flags2=+export_mvs`.
- For each P-frame, block MVs are converted to a dense block-grid motion field (`motion_field`, `motion_valid`) and also used to build a pixel-domain predictor from the previous decoded frame.
- Predictor backend can be `cpu` (NumPy block copy) or `torch` (GPU dense mapping from block MVs).
- Residual is defined as pixel-domain error:
  - `residual_rgb[t] = decoded_rgb[t] - predicted_rgb[t]` for P-frames
  - `residual_rgb[t] = 0` for I-frames (I-frame content is stored in `keyframes_rgb`)
- Reconstruction is performed as:
  - I-frame: `recon = keyframe_rgb`
  - P-frame: `recon = clip(predicted_rgb + residual_rgb, 0, 255)`

This residual is **not** transform-domain codec residual coefficients; it is a diagnostic signal in pixel space.

## Outputs
In `outputs/coffee_martini_cam00/` (or your output dir):
- `viz_motion.mp4`: motion vectors overlaid on decoded frames
- `viz_motion_colorwheel.mp4`: flow colorwheel visualization of the MV field
- `viz_residual.mp4`: signed residual heatmap
- `recon.mp4`: reconstructed frames from `(I-frame + motion + residual)`
- `decomposition_tensors.npz`: lossless tensor dump (`keyframes`, `motion`, `residual`)
- `metrics.json`: per-frame PSNR (and SSIM if enabled), averages, and reconstruction check
  - Includes `pred_to_decoded_psnr` for P-frames to quantify how close MV-only prediction is to decoded frames.
  - Includes `warp_backend`, `warp_seconds_total_pframes`, and `warp_fps_pframes`.

## GSplat extension scaffold
`code/decompose_h264.py` includes `RGBFeatureCodec` with explicit interfaces:
- `encode_features(t, ...) -> FeaturePacket`
- `decode_features(t, ...) -> reconstructed`

Generalization path to GSplat:
- Replace `keyframe_rgb` and `residual_rgb` with GS attribute tensors (e.g., position/scale/opacity/SH channels).
- Keep temporal motion/update field concept for sparse updates.
- Keep packetized per-timestep features and decoder-side reconstruction contract.

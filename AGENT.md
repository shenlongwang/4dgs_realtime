# Agent Notes

## Scope
This repo currently provides a diagnostic H.264 decomposition pipeline to support future feed-forward 4DGS/GSplat streaming work.

## Main entrypoints
- `code/decompose_h264.py`: encode, decompose, reconstruct, evaluate.
- `scripts/run_cam00.sh`: default test run on `dataset/coffee_martini/cam00.mp4`.

## Assumptions
- IP-only H.264 structure (`-bf 0`, `-refs 1`) for straightforward frame-to-frame motion prediction.
- Residual is measured in pixel space against block-motion prediction (diagnostic), not bitstream transform coefficients.

## Planned generalization
- Swap RGB tensors in `FeaturePacket` for GSplat attribute tensors.
- Maintain the same `encode_features/decode_features` contract for temporal packet streaming experiments.

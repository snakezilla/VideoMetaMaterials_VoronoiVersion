# VideoMetamaterials Alignment Log

This log records per-section checks against the `VideoMetamaterials` reference. Any intentional diffs are defended in terms of enabling Voronoi-native research rather than strict replication.

## Section 1: Planning + Repo Instruction Review
- Alignment check: No code changed in this section; only planning and instruction review.
- Diffs: None to defend yet.

## Section 2: Voronoi Pipeline Scripts (Rasterize + Abaqus Batch + VM Formatting)
- Alignment check: VideoMetamaterials does not include Voronoi DXF generation/rasterization; these scripts are additive and preserve the exact dataset layout expected by the inspiration repo (gifs + stress_strain_data.csv + frame_range_data.csv).
- Diffs + rationale:
  - Added DXF rasterization to convert Voronoi interfaces into binary pixel grids. This is new science-specific input, required to bridge Voronoi geometry to the FEA pipeline while still outputting the VideoMetamaterials-compatible format.
  - Added Abaqus batch runner and formatting script to emit the same field GIF names and CSV tables used by VideoMetamaterials. Differences are limited to input provenance (Voronoi vs ETHZ) rather than output schema.

## Section 3: 3D Pipeline Audit (Syntax + Layout)
- Alignment check: `denoising_diffusion_pytorch/`, `src/utils.py`, and `src/normalization.py` remain identical to the inspiration repo; `train_video.py` is a wrapper that reads YAML config and adapts CLI for this repo’s layout.
- Diffs + rationale:
  - `src/training/train_video.py` adds config parsing, sys.path insertion, and CPU/no-fp16 toggles so the pipeline runs in this repo without restructuring files. This is a packaging difference, not a model/algorithm change.
  - `configs/video.yaml`/`configs/video_full.yaml` are local run configs; they don’t alter model code, only parameters.
- Stability check: ran `py_compile` across all repo Python files (25/25) to catch syntax errors.

## Section 4: ETHZ 3D Run + Sampling + Evaluation
- Alignment check: Training and sampling ran through the unmodified VideoMetamaterials 3D pipeline (Unet3D + GaussianDiffusion + Trainer) with matching configuration structure.
- Diffs + rationale:
  - Run executed on CPU with `--no_fp16` for local compatibility; this affects speed only, not outputs.
  - Eval step uses existing `eval_abaqus.py` wrapper; Abaqus executable is missing, so evaluation is skipped, which is an environment limitation rather than a code deviation.

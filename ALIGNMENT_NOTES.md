# Alignment Notes: VideoMetamaterials

This document records alignment checks against the `jhbastek/VideoMetamaterials` repository and documents any intentional deviations. Each section corresponds to a plan segment.

## Section A: ETHZ Data Extraction + Layout
**Reference:** `VideoMetamaterials` data layout (`data/<reference_frame>/{training,validation}/gifs/...` + `stress_strain_data.csv`, `frame_range_data.csv`)

**Aligned work:**
- `scripts/preprocess_ethz.py` extracts ETHZ zips directly into `data/` while preserving the same folder and naming conventions as the reference repo.

**Differences + scientific rationale:**
- Extraction uses Python `zipfile` rather than `unzip` due to the ETHZ zip headers producing Finder/unzip error 79. This is a reliability choice to ensure full dataset integrity on macOS, not a format change.
- No additional conversion is performed because the ETHZ zips already match the reference layout, reducing the chance of introducing preprocessing bias.

## Section B: Dataset Loader + Curve Handling
**Reference:** `VideoMetamaterials/denoising_diffusion_pytorch/video_denoising_diffusion_pytorch.py` dataset logic (stress interpolation + global min/max normalization).

**Aligned work:**
- `src/training/train.py` reads `gifs/<field>/*.gif` and `stress_strain_data.csv` rows, and applies global min/max normalization to stress values (train→val shared).
- `configs/model.yaml` exposes `reference_frame` and `geometry_field` to mirror the data layout.
- `data.image_size` defaults to `96` to match the ETHZ GIF resolution used in the reference.
- Classifier-free guidance is now supported via `training.null_cond_prob` and `sampling.guidance_scale`, mirroring the reference training strategy.
- Diffusion loss defaults to L1, matching the reference implementation.

**Differences + scientific rationale:**
- This project conditions on a 2-channel curve `(strain, stress)` rather than stress-only. We synthesize a strain axis using `data.strain_max` and `data.strain_first_frac` because the model encodes full curves. This supports richer mechanical conditioning and is the key “new science” relative to the reference.
- `frame_range_data.csv` is not used to derive strain (in the reference repo it stores GIF scaling stats, not strain). Ignoring it for strain avoids injecting unrelated normalization metadata into curve conditioning.
- `curve_length` defaults to 11 to match the reference’s 11-frame setting, but remains configurable to explore higher-resolution curve conditioning.

## Section C: Sampling + Output Geometry
**Reference:** `VideoMetamaterials` `Trainer.eval_target` and `save_preds` (generates `geometries.csv`, cleans topology).

**Aligned work:**
- `src/evaluation/sample.py` writes `geometries.csv` as flattened binary topology per row, mirroring the reference output expected by `eval_abaqus.py`.
- Geometry cleanup mirrors the reference (remove isolated pixels, keep largest connected component) to produce manufacturable structures.
 - Sampling supports guidance scale and dynamic thresholding flags in the diffusion config, matching VideoMetamaterials defaults.

**Differences + scientific rationale:**
- No multi-channel GIF predictions are produced because this model generates static 2D masks rather than multi-field video tensors. This is a deliberate reduction to focus on inverse design of topology while leaving field prediction to Abaqus.
- Optional PNG outputs are added for quick visual inspection of generated geometries.

## Section F: 3D (Video) Diffusion Integration
**Reference:** `VideoMetamaterials/denoising_diffusion_pytorch` pipeline and `main.py`.

**Aligned work:**
- Ported `denoising_diffusion_pytorch` and supporting utilities (`src/utils.py`, `src/normalization.py`) to enable 3D temporal diffusion with per‑frame conditioning.
- Added `src/training/train_video.py` plus `configs/video.yaml` to mirror the reference training entrypoint.

**Differences + scientific rationale:**
- Training script is CLI‑driven with guardrails for single‑process runs; this supports reproducible local experiments without requiring distributed launch, while keeping the model and Trainer identical to the reference.
- A tiny subset dataset (`data/mini_small/eulerian`) is used for local sanity training runs to avoid resource exhaustion; full ETHZ training remains available via `data/eulerian`.

## Section D: Abaqus Automation + Evaluation
**Reference:** `VideoMetamaterials/abaqus/abaqus_script.py`, `VideoMetamaterials/abaqus/abq_utils.py`, `VideoMetamaterials/eval_abaqus.py`.

**Aligned work:**
- Abaqus scripts are ported directly to `abaqus/` to preserve simulation settings, output CSV field naming, and GIF creation logic.

**Differences + scientific rationale:**
- `eval_abaqus.py` is CLI-driven here to support multiple runs and sample folders; this makes the evaluation workflow reproducible when iterating on novel generative models.

## Section E: Documentation
**Reference:** `VideoMetamaterials` README dataset layout and workflow.

**Aligned work:**
- `README.md` documents the same ETHZ layout and `reference_frame` switching behavior.

**Differences + scientific rationale:**
- Documentation notes the explicit strain channel and configurable `curve_length`, reflecting the expanded conditioning interface that underpins new research experiments.

# Voronoi-Diffusion + VideoMetamaterials Alignment Plan

This plan is written so another dev can pick up immediately and keep the work consistent with the `VideoMetamaterials` repo (jhbastek) while filling the missing pieces in `voronoi-diffusion`.

## Goals
1) Match the `VideoMetamaterials` dataset structure, file naming, and stress-strain encoding.
2) Add missing preprocessing + automation to generate training pairs, and evaluation/sampling loops.
3) Integrate ETHZ datasets (lagrangian + eulerian) in the local data folder.
4) Keep changes minimal and consistent with the inspiration repo so new work slots in.

## Current Status
- Repo: `/Volumes/Storage (Mac Only)/voronoi-diffusion`
- ETHZ downloads:
  - `data/pretrained.zip` (downloaded)
  - `data/lagrangian.zip` (downloaded)
  - `data/eulerian.zip` (manual download in progress)
- `voronoi-diffusion` currently expects `data/processed/train` and `data/processed/val` with per-sample `*.png` and `*.csv` pairs. This does NOT align with `VideoMetamaterials`.

## Recent Updates (this session)
- Added `AGENTS.md` to enforce alignment with `VideoMetamaterials` when replacing/removing lines.
- Updated `src/training/train.py` dataset loader to:
  - Detect `VideoMetamaterials` layout (`gifs/<field>/*.gif`, `stress_strain_data.csv`, `frame_range_data.csv`).
  - Load geometry from GIFs (first frame) for `topo`, with PNG/NPY fallback.
  - Build implicit strain from frame ranges and normalize stress globally to `[-1, 1]`.
  - Share stress normalization between train/val datasets.
- Audited ETHZ zip contents: they already match `VideoMetamaterials` layout (`gifs/*`, `stress_strain_data.csv`, `frame_range_data.csv`), with 96x96 GIFs and 51-point stress rows.
- Added CFG-ready training and sampling knobs (null conditioning, guidance scale) plus dynamic threshold and configurable loss in diffusion.
- Ported Abaqus automation scripts and added ETHZ extraction utility; updated sampling to emit `geometries.csv` with connectivity cleanup.
- Added VideoMetamaterials 3D diffusion pipeline (`denoising_diffusion_pytorch`, `src/utils.py`, `src/normalization.py`) and a dedicated training entry point (`src/training/train_video.py`) with `configs/video.yaml`.
- Extracted ETHZ datasets into `data/eulerian` and `data/lagrangian`; pretrained checkpoint unpacked under `data/pretrained`.
- Created `data/target_responses.csv` from the first ETHZ stress curve for eval_target sampling.
- Ran a CPU sanity train on a tiny ETHZ subset (`data/mini_small/eulerian`) and generated samples via eval_target; sampling output stored under `runs/ethz_3d/eval_target_w_5.0_1/step_1/`.
- Ran a 1-step CPU training pass on the full ETHZ eulerian dataset and generated samples under `runs/ethz_3d_full/eval_target_w_5.0_0/step_1/`.
- Added `docs/VORONOI_DATA_CONTRACT.md` defining a Voronoi-native dataset contract that preserves VideoMetamaterials layout and indexing.
- Added `docs/INSPO_ALIGNMENT_LOG.md` to record per-section comparisons against `VideoMetamaterials`.
- Added Voronoi-native pipeline scripts:
  - `scripts/voronoi_rasterize.py` (DXF -> pixel masks + geometries.csv).
  - `scripts/voronoi_abaqus_batch.py` (batch Abaqus runs).
  - `scripts/voronoi_format_vm.py` (Abaqus outputs -> VideoMetamaterials dataset).
- Audited Python files with `py_compile` (25 files) to validate syntax stability.
- Re-ran 3D eval on ETHZ eulerian using `train_video.py` with `--load_step 1 --train_steps 0` (CPU, 20-step DDIM); outputs at `runs/ethz_3d_full/eval_target_w_5.0_2/step_1/`.
- Attempted re-extraction via `scripts/preprocess_ethz.py`; extraction timed out in this session, but datasets already exist under `data/eulerian` and `data/lagrangian`.
- Attempted Abaqus evaluation on the new sample; skipped because `abaqus` executable is not available.

## Execution Plan (Voronoi-Native Modular Integration)
1) Define modular pipeline stages and align with `VideoMetamaterials` data layout. (done)
2) Implement missing Voronoi pipeline scripts (rasterize, Abaqus batch, VM formatting).
3) Systematically audit 3D pipeline files for error risks and document diffs vs inspiration repo.
4) Run ETHZ extraction + 3D training + sampling + evaluation; log outputs and checks.

## Reference: VideoMetamaterials Structure + Encoding (from repo inspection)
- Required dataset layout in `data/<reference_frame>/`:
  - `training/gifs/{topo,s_mises,s_22,ener,...}/<index>.gif` where index is `0..N-1`.
  - `validation/gifs/...` in the same layout.
  - `frame_range_data.csv`: columns `Xleft,Xright,Xtotal` per sample.
  - `stress_strain_data.csv`: columns of stress values per sample (no header; values only).
- Target curve CSV format:
  - Each target curve is a single row of stress values only (no strain column, no header).
  - Exactly 11 values (their code uses `curve_length=11`).
- Encoding logic:
  - Strain is implicit from frame index (`0..10`) and interpolated to `frame_range_data.csv` range.
  - Stress data is min-max normalized globally to `[-1, 1]`.
  - Conditioning uses per-frame stress values (interpolated) + global normalization.

## Major Gaps in voronoi-diffusion
1) No data preprocessing pipeline (DXF/FEA -> gifs + CSVs in the VideoMetamaterials format).
2) No evaluation sampling script (`src/evaluation` is empty).
3) No Abaqus automation scripts.
4) Dataset encoding currently expects per-sample `*.csv` curves rather than a single `stress_strain_data.csv` table.

## Deliverables to Implement (Minimal Changes, Max Similarity)

### A) Add Abaqus Automation (mirror VideoMetamaterials)
Create the following files, modeled after the VideoMetamaterials repo:
- `abaqus/abaqus_script.py`
  - Reads pixel geometries from CSV or directory of masks.
  - Runs Abaqus simulation for each geometry.
  - Extracts per-frame field outputs: `s_mises`, `s_22`, `ener`, etc.
  - Writes per-sample GIFs and `frame_range_data.csv` + `stress_strain_data.csv`.
- `abaqus/abq_utils.py`
  - Utility helpers to save fields, flatten outputs, and write GIFs.
- `eval_abaqus.py`
  - Loads generated geometry outputs and evaluates with Abaqus for metrics.

Notes:
- Keep naming identical to VideoMetamaterials; `index.gif` numbering must align with rows in `stress_strain_data.csv`.
- Default `pixels` should match dataset size (VideoMetamaterials uses `96 // 2` in eval).

### B) Add Preprocessing Script (bridge ETHZ data or DXFs to repo format)
Add `scripts/preprocess_ethz.py`:
- Input: ETHZ dataset (lagrangian/eulerian) or generated outputs.
- Output: `data/<reference_frame>/training` and `data/<reference_frame>/validation` in VideoMetamaterials structure.
- Steps:
  1) Unzip ETHZ data into `data/raw/ethz/{lagrangian,eulerian}`.
  2) Convert to GIFs per field (`topo`, `s_mises`, `s_22`, `ener`).
  3) Write `frame_range_data.csv` and `stress_strain_data.csv` with stress values only.
  4) Ensure `0..N-1` indexing; use deterministic ordering.

### C) Update Dataset Loader to VideoMetamaterials Format
Modify `src/training/train.py` dataset to support:
- `data/<reference_frame>/training/gifs/topo/*.gif` and related field GIFs.
- `data/<reference_frame>/training/stress_strain_data.csv`
- `data/<reference_frame>/training/frame_range_data.csv`
- For validation, same layout.

Implementation details:
- Replace per-sample CSV loading with row-based loading from `stress_strain_data.csv`.
- Resample stress series to `curve_length` if needed.
- Build implicit strain from frame_range (per VideoMetamaterials)
- Normalize stress values globally to `[-1, 1]` using min/max across dataset (cache at dataset init).

Status: Partially implemented in `src/training/train.py`. Remaining:
- Add config wiring in `configs/model.yaml` for `geometry_field` (or equivalent).
- Validate normalization + frame range handling against `VideoMetamaterials` code paths.

### D) Add Sampling/Evaluation Script
Add `src/evaluation/sample.py` (mirroring VideoMetamaterials `Trainer.eval_target` behavior):
- Load checkpoint.
- Read target curves CSV (rows of 11 stress values).
- Generate `geometries.csv` (pixel grids) + optional GIF previews.
- Save outputs to `results/<run_name>/`.

### E) Wiring for ETHZ Lagrangian/Eulerian Usage
- Provide a config flag in `configs/model.yaml` or CLI arg for `reference_frame` in dataset loader.
- Allow switching between `data/lagrangian` and `data/eulerian` directories without code change.

## ETHZ Dataset Download Fix
The ETHZ download requires the DSpace API and correct bitstream URLs. Next steps:
1) Use the DSpace `server/api` to locate the dataset item for handle `20.500.11850/665664`.
2) From the item, list bitstreams and identify `eulerian.zip`.
3) Download with:
   - `curl -L 'https://www.research-collection.ethz.ch/server/api/core/bitstreams/<bitstream_id>/content' -o data/eulerian.zip`

If manual URL is available from the dataset page, use it directly.

## Assumptions / External Requirements
- Abaqus license + CLI (`abaqus` command) on the machine.
- FEA scripts expect standard Abaqus Python environment.
- GPU acceleration for diffusion training (user will configure).

## Proposed Execution Steps (ordered)
1) Resolve ETHZ `eulerian.zip` download; unzip `lagrangian.zip` and `pretrained.zip`.
2) Inspect ETHZ folder structure to map which files to `topo`, `s_mises`, `s_22`, `ener` GIFs.
3) Implement preprocessing script to generate the VideoMetamaterials dataset format.
4) Finish dataset loader wiring in `configs/model.yaml` and verify curve normalization behavior.
5) Make `CurveEncoder` robust to short curves (`curve_length=11`) to avoid pooling collapse.
6) Implement sampling script in `src/evaluation/sample.py`.
7) Port Abaqus automation scripts from VideoMetamaterials with minimal modifications for Voronoi.
8) Update README with dataset layout + usage instructions.

## Validation Checklist
- Dataset loader reads `stress_strain_data.csv` rows correctly.
- GIF indices align with stress row index.
- Model can train on ETHZ data without changing `configs/model.yaml` except for `data.train_dir`.
- Sampling script accepts target curve CSV with 11 stress values and outputs `geometries.csv`.

## Future Work Notes
- Make `CurveEncoder` safe for short curves by adjusting pooling depth or using adaptive pooling only.
- Add sanity checks for GIF count vs CSV row count to avoid silent misalignment.
- Add a small CLI probe to print dataset stats (min/max stress, sample counts).

## Open Questions
- Confirm whether ETHZ provides per-frame stress/strain in existing CSVs or we need to derive from fields.
- Confirm if we should store strain explicitly or match the implicit scheme from VideoMetamaterials.
- Confirm desired image resolution (VideoMetamaterials uses 96x96).
- Confirm target curve length for training (default 11 per repo vs 100 in current config).

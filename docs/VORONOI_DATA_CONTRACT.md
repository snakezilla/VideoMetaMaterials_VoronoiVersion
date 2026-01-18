# Voronoi-Native Data Contract (VideoMetamaterials-Compatible)

This contract defines how Voronoi-generated geometries flow into the 3D diffusion pipeline
without changing the VideoMetamaterials dataset expectations.

## 1) Canonical Dataset Layout

All Voronoi datasets must be written into the VideoMetamaterials structure:

```
data/
└── <reference_frame>/
    ├── training/
    │   ├── gifs/
    │   │   ├── topo/0.gif
    │   │   ├── s_mises/0.gif
    │   │   ├── s_22/0.gif
    │   │   └── ener/0.gif
    │   ├── stress_strain_data.csv
    │   └── frame_range_data.csv
    └── validation/
        ├── gifs/...
        ├── stress_strain_data.csv
        └── frame_range_data.csv
```

For `reference_frame=lagrangian`, `gifs/u_1/` and `gifs/u_2/` must also exist.

## 2) File Naming + Indexing

- GIF filenames must be integer indices (`0.gif`, `1.gif`, ...).
- Index `i` must correspond to row `i` in both `stress_strain_data.csv`
  and `frame_range_data.csv`.
- Use dense, contiguous indices starting at 0.

## 3) CSV Semantics

`stress_strain_data.csv`:
- Each row is a stress curve (no header).
- ETHZ uses 51 points; the training pipeline can resample to 11 frames.
- Values are raw (un-normalized) stresses.

`frame_range_data.csv`:
- Eulerian rows: `[max_s_mises, min_s_22, max_s_22, max_strain_energy]`
- Lagrangian rows: `[min_u_1, max_u_1, min_u_2, max_u_2, max_s_mises, min_s_22, max_s_22, max_strain_energy]`
- These values are used to normalize GIF frames, not the stress curves.

## 4) Voronoi Input Artifacts

For traceability, each generated Voronoi sample should be stored in raw form:

```
data/voronoi/raw/
├── dxf/                 # Voronoi DXF files
├── json/                # Generator metadata per sample
└── index.csv            # row_id -> dxf/json mapping
```

`index.csv` must map each row index `i` to its source geometry:

```
row_id,dxf_path,json_path
0,data/voronoi/raw/dxf/voronoi_0000.dxf,data/voronoi/raw/json/voronoi_0000.json
```

## 5) Required Resolution + Frames

- GIF resolution must match the training config (default `96x96`).
- Frame count must match `data.num_frames` (default 11).
- Stress curves can be longer and are resampled in training.

## 6) Contract Compatibility Rule

No new fields or filenames may break the VideoMetamaterials expectations.
Any Voronoi-specific metadata must live outside the `data/<reference_frame>/`
folder or in non-conflicting filenames.

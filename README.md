# Voronoi Microstructure Inverse Design via Conditional Diffusion

A research pipeline that combines high-fidelity FEA (Abaqus) with conditional diffusion generative models for inverse design of multimaterial Voronoi microstructures.

## 🎯 Project Overview

This project implements inverse design: given a target stress-strain curve, generate manufacturable Voronoi microstructure designs (DXF files) that achieve that mechanical response.

**Key Novel Contributions:**
1. **Multimaterial Voronoi Microstructures** — First diffusion-based inverse design for manufacturable Voronoi tessellations
2. **Full Stress-Strain Conditioning** — Condition on entire nonlinear curves, not just summary metrics
3. **End-to-End Validation** — DXF → Abaqus → Train → Sample → DXF → Validate loop
4. **Physics-Aware Training** — Geometry regularizers for manufacturable designs

## 📁 Project Structure

```
voronoi-diffusion/
├── abaqus/
│   ├── abaqus_script.py      # Abaqus evaluation script
│   └── abq_utils.py          # Abaqus helpers
├── configs/
│   └── model.yaml           # Training configuration
├── data/
│   ├── raw/                  # Generated DXF files
│   └── processed/            # Preprocessed masks + curves
├── eval_abaqus.py            # Abaqus evaluation driver
├── src/
│   ├── data_generation/
│   │   └── voronoi_generator.py  # Voronoi → DXF
│   ├── models/
│   │   ├── curve_encoder.py      # Stress-strain encoder
│   │   ├── unet.py               # Diffusion UNet
│   │   └── diffusion.py          # DDPM/DDIM
│   ├── training/
│   │   ├── train.py              # Training script
│   │   └── losses.py             # Physics-aware losses
│   └── evaluation/               # Validation scripts
├── scripts/                  # Utility scripts
│   └── preprocess_ethz.py    # ETHZ dataset extraction
├── tests/                    # Unit tests
└── requirements.txt
```

## 🚀 Quick Start

### Installation

```bash
# Clone and install
cd voronoi-diffusion
pip install -r requirements.txt

# Configure accelerate
accelerate config
```

### Generate Training Data

```bash
# Generate Voronoi microstructures
python -m src.data_generation.voronoi_generator \
    --output ./data/raw \
    --n_samples 100

# Extract ETHZ datasets into VideoMetamaterials layout
python scripts/preprocess_ethz.py --data_root data
```

### Train the Model

```bash
# Train with default config
accelerate launch src/training/train.py --config configs/model.yaml

# Resume from checkpoint
accelerate launch src/training/train.py --resume runs/checkpoint_epoch100.pt
```

### 3D Video Training (VideoMetamaterials-aligned)

```bash
# Train the 3D temporal model (small sanity config)
venv/bin/python src/training/train_video.py --config configs/video.yaml --cpu --no_fp16
```

`configs/video.yaml` points to a small ETHZ subset under `data/mini_small`. Switch `data.data_root` to `./data` for full ETHZ training.

### Generate Designs

```bash
# Sample designs for target curves
python src/evaluation/sample.py \
    --checkpoint runs/final_epoch500.pt \
    --targets data/target_responses.csv \
    --out_dir results/samples
```

## 🔧 Configuration

Edit `configs/model.yaml` to customize:

- **Model architecture**: UNet channels, attention layers
- **Curve encoder**: Hidden dimensions, attention
- **Diffusion**: Timesteps, schedule, objective
- **Training**: Learning rate, batch size, epochs
- **Loss weights**: BCE, dice, geometry regularizers

### VideoMetamaterials-Compatible Dataset Layout

The ETHZ datasets already match the `VideoMetamaterials` folder structure:

```
data/
├── eulerian/
│   ├── training/
│   │   ├── gifs/{topo,s_mises,s_22,ener}/*.gif
│   │   ├── stress_strain_data.csv
│   │   └── frame_range_data.csv
│   └── validation/...
└── lagrangian/
    ├── training/
    │   ├── gifs/{topo,u_1,u_2,s_mises,s_22,ener}/*.gif
    │   ├── stress_strain_data.csv
    │   └── frame_range_data.csv
    └── validation/...
```

Set `data.reference_frame` in `configs/model.yaml` to switch between `eulerian` and `lagrangian`. The loader will read geometry from `gifs/topo/*.gif` and stress curves from `stress_strain_data.csv`, then normalize stress globally to `[-1, 1]`.

For stress-strain conditioning, `data.curve_length` controls how many points are resampled from the ETHZ curves (default `11` to match the 11-frame VideoMetamaterials setup). `data.strain_max` and `data.strain_first_frac` control the synthetic strain axis used alongside stress values.
ETHZ GIFs are `96x96`, so set `data.image_size: 96` to avoid resampling.

## 📊 Key Components

### CurveEncoder
Embeds stress-strain curves using 1D CNN + attention:
```python
from src.models.curve_encoder import CurveEncoder
encoder = CurveEncoder(curve_length=100, output_dim=512)
embedding = encoder(curve)  # [B, 2, L] → [B, 512]
```

### UNet with Cross-Attention
Generates masks conditioned on curve embeddings:
```python
from src.models.unet import UNet
unet = UNet(in_channels=1, out_channels=1, cond_dim=512)
pred = unet(noisy_mask, timestep, curve_embedding, curve_features)
```

### Physics-Aware Losses
Geometry regularizers for manufacturable designs:
- Perimeter penalty (smooth boundaries)
- Connectivity penalty (no disconnected regions)
- Minimum feature size penalty

## 📚 Based On

- [VideoMetamaterials](https://github.com/jhbastek/VideoMetamaterials) — Nature MI 2023
- [Imagen Video](https://imagen.research.google/video/) — Video diffusion architecture

## 📜 License

MIT License

## 📧 Contact

For questions about this research project, please reach out.

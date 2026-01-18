import argparse
import csv
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import networkx as nx
import torch
import yaml

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.unet import UNet
from models.curve_encoder import CurveEncoder
from models.diffusion import GaussianDiffusion


def _read_numeric_rows(path: Path) -> List[List[float]]:
    rows: List[List[float]] = []
    if not path.exists():
        return rows
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            cleaned = [value.strip() for value in row if value.strip() != ""]
            if not cleaned:
                continue
            try:
                values = [float(value) for value in cleaned]
            except ValueError:
                continue
            rows.append(values)
    return rows


def _resample_1d(values: np.ndarray, target_length: int) -> np.ndarray:
    if values.shape[0] == target_length:
        return values
    x_old = np.linspace(0, 1, values.shape[0])
    x_new = np.linspace(0, 1, target_length)
    return np.interp(x_new, x_old, values)


def _build_strain(length: int, strain_max: float, strain_first_frac: float) -> np.ndarray:
    if length <= 0:
        return np.zeros((0,), dtype=np.float32)
    strain = np.linspace(0.0, strain_max, num=length, dtype=np.float32)
    if length > 0:
        strain[0] = strain_first_frac * strain_max
    return strain


def _resample_stress(
    strain: Optional[np.ndarray],
    stress: np.ndarray,
    target_length: int,
    strain_max: float,
    strain_first_frac: float
) -> Tuple[np.ndarray, np.ndarray]:
    if stress.shape[0] == target_length:
        if strain is None:
            strain = _build_strain(target_length, strain_max, strain_first_frac)
        return strain, stress

    if strain is None:
        given = np.linspace(0.0, strain_max, num=stress.shape[0], dtype=np.float32)
    else:
        given = strain.astype(np.float32)

    eval_points = np.linspace(0.0, strain_max, num=target_length, dtype=np.float32)
    if target_length > 0:
        eval_points[0] = strain_first_frac * strain_max

    stress_resampled = np.interp(eval_points, given, stress).astype(np.float32)
    return eval_points, stress_resampled


def _load_target_curves(
    path: Path,
    strain_max: float,
    strain_first_frac: float
) -> List[Tuple[np.ndarray, np.ndarray]]:
    rows = _read_numeric_rows(path)
    if not rows:
        raise ValueError(f"No numeric rows found in {path}")

    if len(rows) > 1 and all(len(row) == 2 for row in rows):
        strain = np.array([row[0] for row in rows], dtype=np.float32)
        stress = np.array([row[1] for row in rows], dtype=np.float32)
        return [(strain, stress)]

    curves: List[Tuple[np.ndarray, np.ndarray]] = []
    for row in rows:
        stress = np.array(row, dtype=np.float32)
        strain = _build_strain(stress.shape[0], strain_max, strain_first_frac)
        curves.append((strain, stress))
    return curves


def _resolve_train_dir(data_cfg: dict) -> Path:
    train_dir = Path(data_cfg["train_dir"])
    reference_frame = data_cfg.get("reference_frame")
    if reference_frame:
        data_root = Path(data_cfg.get("data_root", "./data"))
        train_dir = data_root / reference_frame / "training"
    return train_dir


def _compute_stress_norm(train_dir: Path) -> Optional[Tuple[float, float]]:
    stress_path = train_dir / "stress_strain_data.csv"
    rows = _read_numeric_rows(stress_path)
    if not rows:
        return None
    values = np.array(rows, dtype=np.float32)
    return float(np.min(values)), float(np.max(values))


def _apply_stress_norm(stress: np.ndarray, stress_norm: Tuple[float, float]) -> np.ndarray:
    stress_min, stress_max = stress_norm
    if stress_max > stress_min:
        stress = (stress - stress_min) / (stress_max - stress_min)
        return stress * 2 - 1
    return stress * 0.0


def _create_graph(image: np.ndarray) -> nx.Graph:
    hx, hy = np.where(image[1:] & image[:-1])
    h_units = np.array([hx, hy]).T
    h_starts = [tuple(n) for n in h_units]
    h_ends = [tuple(n) for n in h_units + (1, 0)]
    horizontal_edges = zip(h_starts, h_ends)

    vx, vy = np.where(image[:, 1:] & image[:, :-1])
    v_units = np.array([vx, vy]).T
    v_starts = [tuple(n) for n in v_units]
    v_ends = [tuple(n) for n in v_units + (0, 1)]
    vertical_edges = zip(v_starts, v_ends)

    graph = nx.Graph()
    graph.add_edges_from(horizontal_edges)
    graph.add_edges_from(vertical_edges)
    return graph


def _clean_pred(geom_pred_raw: np.ndarray, pixels: int) -> np.ndarray:
    geom_pred_raw = geom_pred_raw.copy()
    geom_pred_raw[geom_pred_raw < 0.5] = 0
    geom_pred_raw[geom_pred_raw >= 0.5] = 1

    geom_pred = geom_pred_raw.astype("int")
    geom_red_full = np.zeros(geom_pred.shape).reshape(-1, pixels, pixels).astype("int")

    for i in range(geom_pred.shape[0]):
        geom_pred_cur = geom_pred[i].reshape(pixels, pixels)

        for j in range(pixels):
            for k in range(pixels):
                neighbours = np.full(4, True)
                if j != 0 and not geom_pred_cur[j - 1, k]:
                    neighbours[0] = False
                if j != pixels - 1 and not geom_pred_cur[j + 1, k]:
                    neighbours[1] = False
                if k != 0 and not geom_pred_cur[j, k - 1]:
                    neighbours[2] = False
                if k != pixels - 1 and not geom_pred_cur[j, k + 1]:
                    neighbours[3] = False
                if (~neighbours).all():
                    geom_pred_cur[j, k] = 0

        graph = _create_graph(geom_pred_cur)
        max_edges = 0
        largest_graph_idx = 0
        for idx, comp in enumerate(nx.connected_components(graph)):
            no_edges = len(comp)
            if max_edges < no_edges:
                largest_graph_idx = idx
                max_edges = no_edges

        geom_red = np.zeros((pixels, pixels)).astype("int")
        if max_edges > 0:
            for edge in list(nx.connected_components(graph))[largest_graph_idx]:
                geom_red[edge[0], edge[1]] = 1

        geom_red_full[i, :, :] = geom_red

    return geom_red_full.reshape(-1, pixels ** 2)


def _append_geometries(
    csv_path: Path,
    samples: np.ndarray,
    threshold: float,
    clean: bool
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    geom = samples[:, 0]
    pixels = geom.shape[-1]
    if clean:
        flattened = _clean_pred(geom, pixels)
    else:
        flattened = (geom >= threshold).astype(np.uint8).reshape(geom.shape[0], -1)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        for row in flattened:
            writer.writerow(row.tolist())


def _save_pngs(
    out_dir: Path,
    samples: np.ndarray,
    target_idx: int,
    start_idx: int,
    threshold: Optional[float]
) -> None:
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(samples.shape[0]):
        img = samples[i, 0]
        if threshold is not None:
            img = (img >= threshold).astype(np.uint8) * 255
        else:
            img = (img * 255.0).astype(np.uint8)
        Image.fromarray(img).save(out_dir / f"target_{target_idx:03d}_sample_{start_idx + i:03d}.png")


def _apply_ema_shadow(model: torch.nn.Module, shadow: dict) -> None:
    for name, param in model.named_parameters():
        if name in shadow:
            param.data.copy_(shadow[name])


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample Voronoi geometries from target curves.")
    parser.add_argument("--config", type=str, default="configs/model.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--targets", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="results/samples")
    parser.add_argument("--samples_per_target", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--ddim_steps", type=int, default=None)
    parser.add_argument("--use_ddim", action="store_true")
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--no_normalize", action="store_true")
    parser.add_argument("--stress_norm", type=str, default=None, help="Override as 'min,max'")
    parser.add_argument("--save_png", action="store_true")
    parser.add_argument("--png_threshold", type=float, default=0.5)
    parser.add_argument("--no_clean", action="store_true", help="Skip geometry cleanup before saving CSV")
    parser.add_argument("--no_ema", action="store_true", help="Skip EMA weights if present in checkpoint")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    data_cfg = config["data"]
    model_cfg = config["model"]
    sampling_cfg = config.get("sampling", {})

    samples_per_target = args.samples_per_target or sampling_cfg.get("samples_per_target", 1)
    ddim_steps = args.ddim_steps or sampling_cfg.get("ddim_steps", 50)
    use_ddim = args.use_ddim or sampling_cfg.get("use_ddim", True)
    guidance_scale = args.guidance_scale
    if guidance_scale is None:
        guidance_scale = sampling_cfg.get("guidance_scale", 1.0)

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    curve_length = data_cfg["curve_length"]
    strain_max = data_cfg.get("strain_max", 0.2)
    strain_first_frac = data_cfg.get("strain_first_frac", 0.01)

    curve_encoder = CurveEncoder(
        curve_length=curve_length,
        hidden_dims=tuple(model_cfg["curve_encoder"]["hidden_dims"]),
        output_dim=model_cfg["curve_encoder"]["output_dim"],
        dropout=model_cfg["curve_encoder"]["dropout"],
        use_attention=model_cfg["curve_encoder"]["use_attention"],
    ).to(device)

    unet_cfg = model_cfg["unet"]
    cross_attn_context_dim = model_cfg["curve_encoder"]["hidden_dims"][-1]
    unet = UNet(
        in_channels=unet_cfg["in_channels"],
        out_channels=unet_cfg["out_channels"],
        dim=unet_cfg["dim"],
        dim_mults=tuple(unet_cfg["dim_mults"]),
        cond_dim=model_cfg["curve_encoder"]["output_dim"],
        groups=unet_cfg["groups"],
        attn_resolutions=tuple(unet_cfg["attn_resolutions"]),
        image_size=data_cfg["image_size"],
        cross_attn_context_dim=cross_attn_context_dim,
    ).to(device)

    diff_cfg = model_cfg["diffusion"]
    diffusion = GaussianDiffusion(
        model=unet,
        image_size=data_cfg["image_size"],
        timesteps=diff_cfg["timesteps"],
        schedule=diff_cfg["schedule"],
        objective=diff_cfg["objective"],
        clip_denoised=diff_cfg["clip_denoised"],
    ).to(device)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    unet.load_state_dict(checkpoint["unet"])
    curve_encoder.load_state_dict(checkpoint["curve_encoder"])
    if not args.no_ema:
        if "ema_unet_shadow" in checkpoint:
            _apply_ema_shadow(unet, checkpoint["ema_unet_shadow"])
        elif "ema_shadow" in checkpoint:
            _apply_ema_shadow(unet, checkpoint["ema_shadow"])
        if "ema_curve_encoder_shadow" in checkpoint:
            _apply_ema_shadow(curve_encoder, checkpoint["ema_curve_encoder_shadow"])

    unet.eval()
    curve_encoder.eval()

    stress_norm: Optional[Tuple[float, float]] = None
    if args.stress_norm:
        parts = [p.strip() for p in args.stress_norm.split(",")]
        if len(parts) != 2:
            raise ValueError("--stress_norm must be in the form 'min,max'")
        stress_norm = (float(parts[0]), float(parts[1]))
    else:
        stress_norm = _compute_stress_norm(_resolve_train_dir(data_cfg))

    normalize = not args.no_normalize and stress_norm is not None

    target_curves = _load_target_curves(Path(args.targets), strain_max, strain_first_frac)
    out_dir = Path(args.out_dir)
    csv_path = out_dir / "geometries.csv"

    with torch.no_grad():
        for target_idx, (strain, stress) in enumerate(target_curves):
            strain, stress = _resample_stress(
                strain,
                stress,
                curve_length,
                strain_max,
                strain_first_frac
            )

            if normalize and stress_norm is not None:
                stress = _apply_stress_norm(stress, stress_norm)

            # Stress-only curve [1, L]
            curve = stress.reshape(1, -1).astype(np.float32)
            total = samples_per_target
            start_idx = 0
            while start_idx < total:
                batch = min(args.batch_size, total - start_idx)
                curve_batch = torch.tensor(curve, device=device).unsqueeze(0).repeat(batch, 1, 1)
                cond, cond_features = curve_encoder.encode_with_features(curve_batch)

                samples = diffusion.sample(
                    batch,
                    cond=cond,
                    cond_features=cond_features,
                    use_ddim=use_ddim,
                    ddim_steps=ddim_steps,
                    guidance_scale=guidance_scale,
                )

                samples = samples.clamp(-1.0, 1.0).cpu().numpy()
                samples = (samples + 1.0) / 2.0
                _append_geometries(csv_path, samples, args.png_threshold, clean=not args.no_clean)

                if args.save_png:
                    _save_pngs(out_dir, samples, target_idx, start_idx, args.png_threshold)

                start_idx += batch


if __name__ == "__main__":
    main()

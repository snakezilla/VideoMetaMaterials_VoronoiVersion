import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import imageio
import numpy as np


@dataclass
class SampleRecord:
    index: int
    csv_dir: Path


def _load_frames(csv_path: Path) -> np.ndarray:
    data = np.genfromtxt(csv_path, delimiter=",")
    if data.ndim == 1:
        data = data[None, :]
    pixels = int(math.sqrt(data.shape[1]))
    if pixels * pixels != data.shape[1]:
        raise ValueError(f"Frame size is not square in {csv_path}")
    return data.reshape(-1, pixels, pixels)


def _load_stress(csv_path: Path) -> np.ndarray:
    data = np.genfromtxt(csv_path, delimiter=",")
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 2:
        raise ValueError(f"Expected strain,stress columns in {csv_path}")
    return data[:, 1]


def _to_uint8(frames: np.ndarray) -> np.ndarray:
    return (frames * 255).clip(0, 255).astype(np.uint8)


def _ensure_split_dirs(root: Path, split: str, fields: Sequence[str]) -> Dict[str, Path]:
    dirs = {}
    for field in fields:
        field_dir = root / split / "gifs" / field
        field_dir.mkdir(parents=True, exist_ok=True)
        dirs[field] = field_dir
    return dirs


def _save_gif(frames: np.ndarray, path: Path) -> None:
    images = [frame for frame in frames]
    imageio.mimsave(path, images, duration=0.2)


def _frame_range_eulerian(
    s_mises: np.ndarray,
    s_22: np.ndarray,
    ener: np.ndarray,
) -> np.ndarray:
    return np.array([
        float(np.max(s_mises)),
        float(np.min(s_22)),
        float(np.max(s_22)),
        float(np.max(ener)),
    ])


def _frame_range_lagrangian(
    u_1: np.ndarray,
    u_2: np.ndarray,
    s_mises: np.ndarray,
    s_22: np.ndarray,
    ener: np.ndarray,
) -> np.ndarray:
    return np.array([
        float(np.min(u_1)),
        float(np.max(u_1)),
        float(np.min(u_2)),
        float(np.max(u_2)),
        float(np.max(s_mises)),
        float(np.min(s_22)),
        float(np.max(s_22)),
        float(np.max(ener)),
    ])


def _scale_eulerian(
    topo: np.ndarray,
    s_mises: np.ndarray,
    s_22: np.ndarray,
    ener: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frame_range = _frame_range_eulerian(s_mises, s_22, ener)
    if not frame_range.any() == 0:
        if frame_range[0] != 0:
            s_mises = s_mises / frame_range[0]
        denom = frame_range[2] - frame_range[1]
        if denom != 0:
            s_22 = (s_22 - frame_range[1]) / denom
        if frame_range[3] != 0:
            ener = ener / frame_range[3]
    return _to_uint8(topo), _to_uint8(s_mises), _to_uint8(s_22), _to_uint8(ener)


def _scale_lagrangian(
    topo: np.ndarray,
    u_1: np.ndarray,
    u_2: np.ndarray,
    s_mises: np.ndarray,
    s_22: np.ndarray,
    ener: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frame_range = _frame_range_lagrangian(u_1, u_2, s_mises, s_22, ener)
    if not frame_range.any() == 0:
        denom_u1 = frame_range[1] - frame_range[0]
        if denom_u1 != 0:
            u_1 = (u_1 - frame_range[0]) / denom_u1
        denom_u2 = frame_range[3] - frame_range[2]
        if denom_u2 != 0:
            u_2 = (u_2 - frame_range[2]) / denom_u2
        if frame_range[4] != 0:
            s_mises = s_mises / frame_range[4]
        denom_s22 = frame_range[6] - frame_range[5]
        if denom_s22 != 0:
            s_22 = (s_22 - frame_range[5]) / denom_s22
        if frame_range[7] != 0:
            ener = ener / frame_range[7]
    return (
        _to_uint8(topo),
        _to_uint8(u_1),
        _to_uint8(u_2),
        _to_uint8(s_mises),
        _to_uint8(s_22),
        _to_uint8(ener),
    )


def _collect_samples(samples_path: Path) -> List[SampleRecord]:
    records: List[SampleRecord] = []
    for path in sorted(samples_path.glob("abaqus_eval_sample_*")):
        try:
            idx = int(path.name.split("_")[-1])
        except ValueError:
            continue
        csv_dir = path / "csv"
        if (csv_dir / "stress_strain.csv").exists():
            records.append(SampleRecord(index=idx, csv_dir=csv_dir))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Format Abaqus outputs into VideoMetamaterials dataset layout.")
    parser.add_argument("--samples_path", type=str, default="data/voronoi/raster")
    parser.add_argument("--output_root", type=str, default="data/voronoi")
    parser.add_argument("--reference_frame", type=str, default="eulerian", choices=["eulerian", "lagrangian"])
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    samples_path = Path(args.samples_path)
    output_root = Path(args.output_root) / args.reference_frame
    records = _collect_samples(samples_path)

    if args.max_samples is not None:
        records = records[: args.max_samples]

    if not records:
        raise SystemExit(f"No Abaqus samples found under {samples_path}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(records))
    val_count = int(len(records) * args.val_frac)
    val_indices = set(perm[:val_count])

    if args.reference_frame == "eulerian":
        fields = ["topo", "s_mises", "s_22", "ener"]
    else:
        fields = ["topo", "u_1", "u_2", "s_mises", "s_22", "ener"]

    train_dirs = _ensure_split_dirs(output_root, "training", fields)
    val_dirs = _ensure_split_dirs(output_root, "validation", fields)

    train_stress: List[np.ndarray] = []
    val_stress: List[np.ndarray] = []
    train_frame_ranges: List[np.ndarray] = []
    val_frame_ranges: List[np.ndarray] = []

    train_idx = 0
    val_idx = 0

    for i, record in enumerate(records):
        csv_dir = record.csv_dir
        stress_curve = _load_stress(csv_dir / "stress_strain.csv")

        if args.reference_frame == "eulerian":
            topo = _load_frames(csv_dir / "geometry_frames_eul.csv")
            s_mises = _load_frames(csv_dir / "s_mises_frames_eul.csv")
            s_22 = _load_frames(csv_dir / "s_22_frames_eul.csv")
            ener = _load_frames(csv_dir / "strain_energy_dens_frames_eul.csv")
            frame_range = _frame_range_eulerian(s_mises, s_22, ener)
            topo_u8, s_mises_u8, s_22_u8, ener_u8 = _scale_eulerian(topo, s_mises, s_22, ener)
            frame_data = {
                "topo": topo_u8,
                "s_mises": s_mises_u8,
                "s_22": s_22_u8,
                "ener": ener_u8,
            }
        else:
            topo = _load_frames(csv_dir / "geometry_frames_lagr.csv")
            u_1 = _load_frames(csv_dir / "u_1_frames_lagr.csv")
            u_2 = _load_frames(csv_dir / "u_2_frames_lagr.csv")
            s_mises = _load_frames(csv_dir / "s_mises_frames_lagr.csv")
            s_22 = _load_frames(csv_dir / "s_22_frames_lagr.csv")
            ener = _load_frames(csv_dir / "strain_energy_dens_frames_lagr.csv")
            frame_range = _frame_range_lagrangian(u_1, u_2, s_mises, s_22, ener)
            topo_u8, u_1_u8, u_2_u8, s_mises_u8, s_22_u8, ener_u8 = _scale_lagrangian(
                topo, u_1, u_2, s_mises, s_22, ener
            )
            frame_data = {
                "topo": topo_u8,
                "u_1": u_1_u8,
                "u_2": u_2_u8,
                "s_mises": s_mises_u8,
                "s_22": s_22_u8,
                "ener": ener_u8,
            }

        if i in val_indices:
            out_idx = val_idx
            val_idx += 1
            frame_dirs = val_dirs
            val_stress.append(stress_curve)
            val_frame_ranges.append(frame_range)
            split = "validation"
        else:
            out_idx = train_idx
            train_idx += 1
            frame_dirs = train_dirs
            train_stress.append(stress_curve)
            train_frame_ranges.append(frame_range)
            split = "training"

        for field, frames in frame_data.items():
            out_path = frame_dirs[field] / f"{out_idx}.gif"
            _save_gif(frames, out_path)

        print(f"Saved {split} sample {out_idx} from abaqus_eval_sample_{record.index}")

    if train_stress:
        np.savetxt(output_root / "training" / "stress_strain_data.csv", np.stack(train_stress), delimiter=",")
        np.savetxt(output_root / "training" / "frame_range_data.csv", np.stack(train_frame_ranges), delimiter=",")
    if val_stress:
        np.savetxt(output_root / "validation" / "stress_strain_data.csv", np.stack(val_stress), delimiter=",")
        np.savetxt(output_root / "validation" / "frame_range_data.csv", np.stack(val_frame_ranges), delimiter=",")

    print(
        f"Wrote dataset to {output_root} (train={train_idx}, val={val_idx})"
    )


if __name__ == "__main__":
    main()

import argparse
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np


def _resolve_indices(total: int, start: int, end: Optional[int], max_samples: Optional[int]) -> range:
    end_idx = end if end is not None else total
    end_idx = min(end_idx, total)
    if max_samples is not None:
        end_idx = min(end_idx, start + max_samples)
    return range(start, end_idx)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Abaqus batch evaluations for Voronoi geometries.")
    parser.add_argument("--samples_path", type=str, default="data/voronoi/raster")
    parser.add_argument("--pixels", type=int, default=48)
    parser.add_argument("--store_frames", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    samples_path = Path(args.samples_path)
    geom_csv = samples_path / "geometries.csv"
    if not geom_csv.exists():
        raise SystemExit(f"geometries.csv not found at {geom_csv}")

    geometries = np.genfromtxt(geom_csv, delimiter=",")
    if geometries.ndim == 1:
        total = 1
    else:
        total = geometries.shape[0]

    indices = _resolve_indices(total, args.start, args.end, args.max_samples)
    script_path = Path("abaqus") / "abaqus_script.py"

    for idx in indices:
        command = [
            "abaqus",
            "cae",
            f"noGUI={script_path}",
            "--",
            "--samples_path",
            str(samples_path),
            "--sample_index",
            str(idx),
            "--store_frames",
            str(args.store_frames),
            "--pixels",
            str(args.pixels),
        ]
        print(f"Running Abaqus for sample {idx}/{total - 1}...")
        if args.dry_run:
            print(" ".join(command))
            continue
        try:
            subprocess.run(command, check=False)
        except FileNotFoundError:
            print("abaqus executable not found; aborting batch run.")
            return

    print("Abaqus batch run complete.")


if __name__ == "__main__":
    main()

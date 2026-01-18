import argparse
import csv
import shutil
from pathlib import Path

from src.data_generation.voronoi_generator import VoronoiGenerator, VoronoiParams


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Voronoi DXF + metadata (raw).")
    parser.add_argument("--output_root", type=str, default="data/voronoi/raw")
    parser.add_argument("--n_samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--num_x_cells", type=int, default=10)
    parser.add_argument("--num_y_cells", type=int, default=10)
    parser.add_argument("--noise_level_fraction", type=float, default=0.4)
    parser.add_argument("--interface_type", type=str, default="triangle")
    parser.add_argument("--interface_thickness", type=float, default=0.4)
    parser.add_argument("--border_size", type=float, default=80.0)
    args = parser.parse_args()

    output_root = Path(args.output_root)
    dxf_dir = output_root / "dxf"
    json_dir = output_root / "json"
    dxf_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    params = VoronoiParams(
        seed=args.seed,
        border_size=args.border_size,
        num_x_cells=args.num_x_cells,
        num_y_cells=args.num_y_cells,
        noise_level_fraction=args.noise_level_fraction,
        interface_type=args.interface_type,
        interface_thickness=args.interface_thickness,
    )

    generator = VoronoiGenerator(dxf_dir)
    results = generator.generate_batch(args.n_samples, base_params=params, randomize=args.randomize)

    index_path = output_root / "index.csv"
    with index_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_id", "dxf_path", "json_path"])
        for row_id, result in enumerate(results):
            json_path = result.dxf_path.with_suffix(".json")
            if json_path.exists():
                target_json = json_dir / json_path.name
                if target_json.exists():
                    target_json.unlink()
                shutil.move(str(json_path), str(target_json))
                json_path = target_json
            writer.writerow([row_id, str(result.dxf_path), str(json_path)])

    print(f"Wrote {len(results)} samples to {output_root}")


if __name__ == "__main__":
    main()

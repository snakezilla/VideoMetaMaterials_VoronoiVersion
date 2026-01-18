import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

try:
    import ezdxf
    from shapely.geometry import Polygon
except ImportError as exc:
    raise SystemExit(
        f"Missing dependency: {exc}. Install with: pip install ezdxf shapely pillow"
    ) from exc


def _load_polygons(dxf_path: Path, layer: str = "INTERFACE") -> List[Polygon]:
    doc = ezdxf.readfile(str(dxf_path))
    msp = doc.modelspace()
    entities = list(msp.query(f"LWPOLYLINE[layer=='{layer}']"))
    polygons: List[Polygon] = []

    for entity in entities:
        points = [(p[0], p[1]) for p in entity.get_points()]
        if len(points) < 3:
            continue
        if points[0] != points[-1]:
            points.append(points[0])
        poly = Polygon(points)
        if poly.is_valid and not poly.is_empty:
            polygons.append(poly)

    return polygons


def _assign_holes(polygons: Sequence[Polygon]) -> List[Polygon]:
    sorted_polys = sorted(polygons, key=lambda p: p.area, reverse=True)
    outers: List[Tuple[Polygon, List[Sequence[Tuple[float, float]]]]] = []

    for poly in sorted_polys:
        placed = False
        for idx, (outer, holes) in enumerate(outers):
            if outer.contains(poly):
                holes.append(list(poly.exterior.coords))
                outers[idx] = (outer, holes)
                placed = True
                break
        if not placed:
            outers.append((poly, []))

    with_holes: List[Polygon] = []
    for outer, holes in outers:
        with_holes.append(Polygon(outer.exterior.coords, holes))
    return with_holes


def _scale_points(
    coords: Sequence[Tuple[float, float]],
    border_size: float,
    pixels: int,
) -> List[Tuple[float, float]]:
    scale = (pixels - 1) / border_size
    # Flip y-axis so the DXF origin maps to the bottom-left in image space.
    return [(x * scale, (border_size - y) * scale) for x, y in coords]


def _rasterize(polygons: Sequence[Polygon], border_size: float, pixels: int) -> np.ndarray:
    canvas = Image.new("L", (pixels, pixels), 0)
    draw = ImageDraw.Draw(canvas)

    for poly in polygons:
        exterior = _scale_points(poly.exterior.coords, border_size, pixels)
        draw.polygon(exterior, fill=1)
        for hole in poly.interiors:
            hole_points = _scale_points(hole.coords, border_size, pixels)
            draw.polygon(hole_points, fill=0)

    return np.array(canvas, dtype=np.uint8)


def _load_border_size(json_path: Path, default: float) -> float:
    if not json_path.exists():
        return default
    try:
        with json_path.open("r") as f:
            data = json.load(f)
    except json.JSONDecodeError:
        return default
    return float(data.get("border_size", default))


def _read_index(index_csv: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with index_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Rasterize Voronoi DXF files into pixel masks.")
    parser.add_argument("--index_csv", type=str, default="data/voronoi/raw/index.csv")
    parser.add_argument("--output_root", type=str, default="data/voronoi/raster")
    parser.add_argument("--pixels", type=int, default=48)
    parser.add_argument("--default_border_size", type=float, default=80.0)
    parser.add_argument("--write_png", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    index_csv = Path(args.index_csv)
    if not index_csv.exists():
        raise SystemExit(f"index.csv not found: {index_csv}")

    output_root = Path(args.output_root)
    masks_dir = output_root / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_index(index_csv)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]

    geometries: List[np.ndarray] = []

    for row in rows:
        dxf_path = Path(row["dxf_path"]).expanduser()
        json_path = Path(row.get("json_path", ""))
        if not json_path.is_file():
            json_path = dxf_path.with_suffix(".json")

        if not dxf_path.exists():
            print(f"DXF missing, skipping: {dxf_path}")
            continue

        border_size = _load_border_size(json_path, args.default_border_size)
        polygons = _load_polygons(dxf_path)
        if not polygons:
            print(f"No polygons found in {dxf_path}")
            continue

        polygons = _assign_holes(polygons)
        mask = _rasterize(polygons, border_size=border_size, pixels=args.pixels)
        geometries.append(mask.reshape(-1))

        if args.write_png:
            png_path = masks_dir / f"{row['row_id']}.png"
            Image.fromarray(mask * 255).save(png_path)

    if not geometries:
        raise SystemExit("No geometries were rasterized.")

    geometries_arr = np.stack(geometries, axis=0)
    geom_csv = output_root / "geometries.csv"
    np.savetxt(geom_csv, geometries_arr, delimiter=",")
    print(f"Wrote {geom_csv} with {geometries_arr.shape[0]} geometries")


if __name__ == "__main__":
    main()

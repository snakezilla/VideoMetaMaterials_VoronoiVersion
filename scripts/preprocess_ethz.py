import argparse
import shutil
import zipfile
from pathlib import Path
from typing import Iterable, Tuple


REQUIRED_GIF_FIELDS = ("topo", "s_mises", "s_22", "ener")
LAGRANGIAN_EXTRA_FIELDS = ("u_1", "u_2")


def _iter_top_levels(zip_path: Path) -> Iterable[str]:
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if not info.filename:
                continue
            top = info.filename.split("/", 1)[0]
            if top:
                yield top


def _verify_layout(root: Path, reference_frame: str) -> Tuple[bool, str]:
    training = root / reference_frame / "training"
    validation = root / reference_frame / "validation"
    for split in (training, validation):
        gifs_root = split / "gifs"
        if not gifs_root.exists():
            return False, f"missing gifs folder at {gifs_root}"
        for field in REQUIRED_GIF_FIELDS:
            if not (gifs_root / field).exists():
                return False, f"missing gifs/{field} in {gifs_root}"
        if reference_frame == "lagrangian":
            for field in LAGRANGIAN_EXTRA_FIELDS:
                if not (gifs_root / field).exists():
                    return False, f"missing gifs/{field} in {gifs_root}"
        for csv_name in ("frame_range_data.csv", "stress_strain_data.csv"):
            if not (split / csv_name).exists():
                return False, f"missing {csv_name} in {split}"
    return True, "ok"


def _extract_zip(zip_path: Path, dest_root: Path, force: bool) -> None:
    if not zip_path.exists():
        print(f"zip not found: {zip_path}")
        return
    if not zipfile.is_zipfile(zip_path):
        print(f"not a valid zip (skipping): {zip_path}")
        return

    top_levels = sorted(set(_iter_top_levels(zip_path)))
    if not top_levels:
        print(f"no entries found in {zip_path}")
        return

    if force:
        for top in top_levels:
            out_dir = dest_root / top
            if out_dir.exists():
                shutil.rmtree(out_dir)

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_root)

    for top in top_levels:
        print(f"extracted {zip_path.name} to {dest_root / top}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ETHZ datasets into VideoMetamaterials layout.")
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--eulerian_zip", type=str, default="data/eulerian_manual.zip")
    parser.add_argument("--lagrangian_zip", type=str, default="data/lagrangian.zip")
    parser.add_argument("--pretrained_zip", type=str, default="data/pretrained.zip")
    parser.add_argument("--skip_pretrained", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    _extract_zip(Path(args.eulerian_zip), data_root, force=args.force)
    _extract_zip(Path(args.lagrangian_zip), data_root, force=args.force)

    if not args.skip_pretrained:
        _extract_zip(Path(args.pretrained_zip), data_root, force=args.force)

    for reference_frame in ("eulerian", "lagrangian"):
        ok, reason = _verify_layout(data_root, reference_frame)
        if ok:
            print(f"{reference_frame}: layout OK")
        else:
            print(f"{reference_frame}: layout check failed ({reason})")


if __name__ == "__main__":
    main()

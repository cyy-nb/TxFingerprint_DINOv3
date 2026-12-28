"""Render complex IQ as the fixed-scale images used by the DINOv3 front end.

Two modes:
  export  write PNG previews for inspection and paper figures
  check   verify that rendering is deterministic and scale-preserving

Rendering always uses the shared image functions in
``src/txfpdinov3/data/tx_fp_images.py``. Export can then apply grayscale or
pseudocolor for human viewing without changing the model image functions.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch


def project_root() -> Path:
    """Locate the experiment repository from an env var or by walking upward."""
    override = os.environ.get("RFFI_PROJECT_ROOT")
    if override:
        return Path(override).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "scripts" / "tx_fingerprint").is_dir():
            return parent
    return Path.cwd().resolve()


ROOT = project_root()
sys.path.insert(0, str(ROOT / "src"))

from txfpdinov3.data.tx_fp_images import make_tx_fp_images  # noqa: E402

REPRESENTATIONS = ("constellation_iq", "constellation", "raw_iq", "i_only", "q_only")
PAIRED_IQ_EXPORT = "constellation_and_iq"


def resolve(path: str) -> Path:
    """Resolve a CLI path against the project root unless it is absolute."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def load_rows(path: Path, condition: str | None, rows: list[int], length: int) -> np.ndarray:
    import h5py

    with h5py.File(path, "r") as handle:
        iq = handle["iq"]
        if condition is None:
            index = np.asarray(rows, dtype=np.int64)
        else:
            labels = np.array([v.decode() if isinstance(v, bytes) else v for v in handle["condition"][:]])
            matches = np.nonzero(labels == condition)[0]
            if not len(matches):
                raise SystemExit(f"condition {condition!r} not present in {path}")
            index = matches[np.asarray(rows, dtype=np.int64)]
        return np.asarray(iq[index][:, :length], dtype=np.complex64)


def available_conditions(path: Path) -> list[str]:
    import h5py

    with h5py.File(path, "r") as handle:
        labels = sorted({v.decode() if isinstance(v, bytes) else str(v) for v in handle["condition"][:]})
    if not labels or any(not label or any(not (c.isalnum() or c in "_-") for c in label) for label in labels):
        raise SystemExit("dataset must have nonempty, filename-safe condition labels")
    return labels


def selected_row_labels(path: Path, condition: str | None, rows: list[int]) -> list[str] | None:
    """Return filename suffixes from the experiment metadata when available."""
    import h5py

    with h5py.File(path, "r") as handle:
        if not {"scene_id", "variant"}.issubset(handle):
            return None
        labels = np.arange(len(handle["iq"]), dtype=np.int64)
        if condition is not None:
            conditions = np.array(
                [value.decode() if isinstance(value, bytes) else str(value) for value in handle["condition"][:]]
            )
            labels = np.nonzero(conditions == condition)[0]
        selected = labels[np.asarray(rows, dtype=np.int64)]
        scenes = np.asarray(handle["scene_id"][selected])
        variants = [value.decode() if isinstance(value, bytes) else str(value) for value in handle["variant"][selected]]
    return [f"scene{int(scene):04d}_{variant}" for scene, variant in zip(scenes, variants, strict=True)]


def display_image(image: torch.Tensor, color_mode: str) -> torch.Tensor:
    if color_mode == "native":
        return image
    weights = image.new_tensor([0.299, 0.587, 0.114])[:, None, None]
    intensity = (image * weights).sum(dim=0).clamp(0, 1)
    if color_mode == "grayscale":
        return intensity.unsqueeze(0).repeat(3, 1, 1)
    if color_mode != "color":
        raise ValueError(f"unknown color mode: {color_mode}")
    from matplotlib import colormaps

    colors = colormaps["turbo"](intensity.detach().cpu().numpy())[..., :3].copy()
    return torch.from_numpy(colors).permute(2, 0, 1).float()


def to_png(image: torch.Tensor, path: Path, color_mode: str = "native") -> None:
    from PIL import Image

    array = display_image(image.detach().cpu().clamp(0, 1), color_mode)
    if array.shape[0] == 1:
        array = array.repeat(3, 1, 1)
    data = (array.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(data).save(path)


def export(args) -> int:
    if args.condition == "all":
        if args.npy or not args.data:
            raise SystemExit("--condition all requires an HDF5 dataset via --data")
        from copy import copy

        conditions = available_conditions(resolve(args.data))
        # Validate every selection before writing the first image.
        for condition in conditions:
            load_rows(resolve(args.data), condition, args.rows, args.length)
        for condition in conditions:
            selected = copy(args)
            selected.condition = condition
            selected.prefix = f"{args.prefix}_{condition}"
            export(selected)
        images_per_row = 2 if args.representation == PAIRED_IQ_EXPORT else 1
        print(f"{len(conditions)} conditions, {len(conditions) * len(args.rows) * images_per_row} image(s) total")
        return 0
    if args.npy:
        iq = np.load(args.npy).astype(np.complex64)
        if iq.ndim == 1:
            iq = iq[None, :]
        row_labels = None
    else:
        if not args.data:
            raise SystemExit("provide --data or --npy")
        data_path = resolve(args.data)
        iq = load_rows(data_path, args.condition, args.rows, args.length)
        row_labels = selected_row_labels(data_path, args.condition, args.rows)

    tensor = torch.from_numpy(iq)
    paired = args.representation == PAIRED_IQ_EXPORT
    representations = ("constellation", "raw_iq") if paired else (args.representation,)
    output_root = resolve(args.out_dir)
    # Raw I/Q has a fixed grid. Validate it before writing either output family.
    if paired and tensor.shape[-1] != 2048:
        raise SystemExit("separate constellation and I/Q exports require exactly 2048 samples per row")
    for representation in representations:
        images = make_tx_fp_images(tensor, representation=representation, image_size=args.image_size)
        out_dir = output_root / representation if paired else output_root
        for index in range(images.shape[0]):
            suffix = row_labels[index] if row_labels is not None else f"{index:04d}"
            stem = suffix if args.prefix == "scene" else f"{args.prefix}_{suffix}"
            target = out_dir / f"{stem}.png"
            to_png(images[index], target, args.color_mode)
            print(f"wrote {target}")
        print(f"{images.shape[0]} image(s), representation={representation}, color_mode={args.color_mode}, shape={tuple(images.shape)}")
    return 0


def check(args) -> int:
    if not args.data:
        raise SystemExit("provide --data")
    if args.condition == "all":
        from copy import copy

        for condition in available_conditions(resolve(args.data)):
            selected = copy(args)
            selected.condition = condition
            check(selected)
        return 0
    iq = load_rows(resolve(args.data), args.condition, [0], args.length)
    tensor = torch.from_numpy(iq)

    first = make_tx_fp_images(tensor, "constellation_iq", args.image_size)
    second = make_tx_fp_images(tensor, "constellation_iq", args.image_size)
    if not torch.equal(first, second):
        raise SystemExit("rendering is not deterministic")
    if tuple(first.shape) != (1, 3, args.image_size, args.image_size):
        raise SystemExit(f"unexpected shape {tuple(first.shape)}")
    if float(first.min()) < 0.0 or float(first.max()) > 1.0:
        raise SystemExit("image values escaped [0, 1]")

    # Scale preservation: a constant gain change must change the image. If a
    # per-image normalisation crept in, these would be identical.
    scaled = make_tx_fp_images(tensor * 0.5, "constellation_iq", args.image_size)
    if torch.allclose(first, scaled, atol=1e-3):
        raise SystemExit("gain change did not alter the image; per-image normalisation?")

    print(f"OK rendering shape={tuple(first.shape)} min={first.min():.4f} max={first.max():.4f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("export", "check"):
        p = sub.add_parser(name)
        p.add_argument("--data", help="HDF5 dataset")
        p.add_argument("--condition", help="select this condition, or all to export each dataset condition")
        p.add_argument("--npy", help="raw complex IQ array instead of HDF5")
        p.add_argument("--length", type=int, default=2048)
        p.add_argument("--image-size", type=int, default=448)
        choices = (*REPRESENTATIONS, PAIRED_IQ_EXPORT) if name == "export" else REPRESENTATIONS
        p.add_argument("--representation", default="constellation_iq", choices=choices)
        p.add_argument(
            "--color-mode",
            default="native",
            choices=("native", "grayscale", "color"),
            help="export appearance: original channels, grayscale, or Turbo pseudocolor; does not affect detection",
        )
        p.add_argument("--rows", type=int, nargs="+", default=[0])
        p.add_argument("--out-dir", default="work/iq_images")
        p.add_argument("--prefix", default="scene")

    args = parser.parse_args()
    return export(args) if args.command == "export" else check(args)


if __name__ == "__main__":
    sys.exit(main())

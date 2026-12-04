"""Render complex IQ as the fixed-scale images used by the DINOv3 front end.

Two modes:
  export  write PNG previews for inspection and paper figures
  check   verify that rendering is deterministic and scale-preserving

Rendering always uses the shared image functions in
``src/txfpdinov3/data/tx_fp_images.py`` so a preview and a training input are
produced by exactly the same code path.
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
        if (parent / "pyproject.toml").is_file() and (
            parent / "scripts" / "tx_fingerprint"
        ).is_dir():
            return parent
    return Path.cwd().resolve()


ROOT = project_root()
sys.path.insert(0, str(ROOT / "src"))

from txfpdinov3.data.tx_fp_images import make_tx_fp_images  # noqa: E402

REPRESENTATIONS = ("constellation_iq", "constellation", "raw_iq", "i_only", "q_only")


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


def to_png(image: torch.Tensor, path: Path) -> None:
    from PIL import Image

    array = image.detach().cpu().clamp(0, 1)
    if array.shape[0] == 1:
        array = array.repeat(3, 1, 1)
    data = (array.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(data).save(path)


def export(args) -> int:
    if args.npy:
        iq = np.load(args.npy).astype(np.complex64)
        if iq.ndim == 1:
            iq = iq[None, :]
    else:
        if not args.data:
            raise SystemExit("provide --data or --npy")
        iq = load_rows(resolve(args.data), args.condition, args.rows, args.length)

    tensor = torch.from_numpy(iq)
    images = make_tx_fp_images(
        tensor, representation=args.representation, image_size=args.image_size
    )
    out_dir = resolve(args.out_dir)
    for index in range(images.shape[0]):
        target = out_dir / f"{args.prefix}_{index:04d}.png"
        to_png(images[index], target)
        print(f"wrote {target}")
    print(f"{images.shape[0]} image(s), representation={args.representation}, shape={tuple(images.shape)}")
    return 0


def check(args) -> int:
    if not args.data:
        raise SystemExit("provide --data")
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
        p.add_argument("--condition", help="select rows of this condition")
        p.add_argument("--npy", help="raw complex IQ array instead of HDF5")
        p.add_argument("--length", type=int, default=2048)
        p.add_argument("--image-size", type=int, default=448)
        p.add_argument("--representation", default="constellation_iq", choices=REPRESENTATIONS)
        p.add_argument("--rows", type=int, nargs="+", default=[0])
        p.add_argument("--out-dir", default="work/iq_images")
        p.add_argument("--prefix", default="scene")

    args = parser.parse_args()
    return export(args) if args.command == "export" else check(args)


if __name__ == "__main__":
    sys.exit(main())

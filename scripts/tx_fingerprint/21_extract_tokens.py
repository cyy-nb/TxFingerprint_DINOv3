"""Extract full DINOv3 patch tokens for the two token-fusion branches.

The cache is deliberately written as a float16 memory-mapped array. At 448 px,
one branch has 784 patch tokens of width 384; storing both branches for one
channel is about 25 GB. Float16 halves that versus float32, and the values are
only inputs to a small trainable fusion head. The frozen backbone itself still
runs in fp16 autocast.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path
from queue import Queue

import h5py
import numpy as np
import torch

from txfpdinov3.data.spectrogram import to_backbone_input
from txfpdinov3.data.tx_fp_images import make_tx_fp_images
from txfpdinov3.models.dinov3 import DinoV3Embedder

_ROOT = Path(__file__).resolve().parents[2]
BRANCHES = ("constellation", "raw_iq")


def condition_rows(handle: h5py.File, condition: str) -> np.ndarray:
    labels = np.array([value.decode() for value in handle["condition"][:]])
    return np.nonzero(labels == condition)[0].astype(np.int64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", default="datasets/tx_fingerprint/token_2048_3000scene.h5"
    )
    parser.add_argument("--condition", required=True)
    parser.add_argument(
        "--backbone",
        default="models/facebook/dinov3-vits16-pretrain-lvd1689m",
    )
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--out-dir", default="work/tx_fingerprint/token_cache"
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue a preallocated cache from its last completed row",
    )
    args = parser.parse_args()

    data_path = _ROOT / args.data
    out_dir = _ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    token_path = out_dir / f"{args.condition}_tokens_fp16.npy"
    cls_path = out_dir / f"{args.condition}_cls_fp16.npy"
    rows_path = out_dir / f"{args.condition}_rows.npy"
    meta_path = out_dir / f"{args.condition}_meta.json"

    with h5py.File(data_path, "r") as handle:
        rows = condition_rows(handle, args.condition)
        profile = {
            "profile_id": (
                str(handle.attrs["profile_id"])
                if "profile_id" in handle.attrs
                else None
            ),
            "profile_sha256": (
                str(handle.attrs["profile_sha256"])
                if "profile_sha256" in handle.attrs
                else None
            ),
        }
        if args.limit:
            rows = rows[: args.limit]
        length = int(handle["iq"].shape[1])
        iq = torch.from_numpy(handle["iq"][rows].astype(np.complex64))
    total = len(rows)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embedder = DinoV3Embedder(
        _ROOT / args.backbone, device=device, amp=device.type == "cuda"
    )
    patch_grid = args.image_size // 16
    token_count = patch_grid * patch_grid
    hidden = embedder.hidden_size

    if token_path.exists() and meta_path.exists() and not args.overwrite:
        existing = np.load(token_path, mmap_mode="r")
        saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        saved_rows = np.load(rows_path)
        if existing.shape != (total, 2, token_count, hidden):
            raise SystemExit(
                f"existing cache shape {existing.shape} does not match "
                f"{(total, 2, token_count, hidden)}"
            )
        if not np.array_equal(saved_rows, rows):
            raise SystemExit("existing token cache row mapping does not match")
        if (
            saved_meta.get("profile_id") != profile["profile_id"]
            or saved_meta.get("profile_sha256") != profile["profile_sha256"]
        ):
            raise SystemExit("existing token cache belongs to a different profile")
        if saved_meta.get("complete") is not True:
            raise SystemExit("existing token cache is not marked complete")
        print(f"reusing {token_path}")
        return

    start_row = 0
    if token_path.exists() and rows_path.exists() and not args.overwrite:
        tokens = np.load(token_path, mmap_mode="r+")
        cls_out = np.load(cls_path, mmap_mode="r+")
        saved_rows = np.load(rows_path)
        if tokens.shape != (total, len(BRANCHES), token_count, hidden):
            raise SystemExit("existing token cache has the wrong shape")
        if not np.array_equal(saved_rows, rows):
            raise SystemExit("existing token cache row mapping does not match")
        if not args.resume:
            raise SystemExit(
                "preallocated cache has no completion metadata; rerun with --resume"
            )
        nonzero = np.flatnonzero(np.any(tokens[:, 0], axis=(1, 2)))
        start_row = min(int(nonzero[-1]) + 1, total) if nonzero.size else 0
        print(f"resuming at row {start_row}/{total}", flush=True)
    else:
        tokens = np.lib.format.open_memmap(
            token_path,
            mode="w+",
            dtype=np.float16,
            shape=(total, len(BRANCHES), token_count, hidden),
        )
        cls_out = np.lib.format.open_memmap(
            cls_path,
            mode="w+",
            dtype=np.float16,
            shape=(total, len(BRANCHES), hidden),
        )
        np.save(rows_path, rows)

    def prepare(start: int, stop: int) -> dict[str, torch.Tensor]:
        chunk = iq[start:stop]
        return {
            branch: make_tx_fp_images(
                chunk, representation=branch, image_size=args.image_size
            )
            for branch in BRANCHES
        }

    started = time.perf_counter()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    pending: Queue = Queue(maxsize=4)
    starts = list(range(start_row, total, args.batch_size))

    def producer() -> None:
        window: list[tuple[int, concurrent.futures.Future]] = []
        iterator = iter(starts)
        for _ in range(4):
            start = next(iterator, None)
            if start is None:
                break
            stop = min(start + args.batch_size, total)
            window.append((start, pool.submit(prepare, start, stop)))
        while window:
            start, future = window.pop(0)
            images = future.result()
            next_start = next(iterator, None)
            if next_start is not None:
                next_stop = min(next_start + args.batch_size, total)
                window.append(
                    (next_start, pool.submit(prepare, next_start, next_stop))
                )
            pending.put((start, images))

    import threading

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()

    for batch_index in range(len(starts)):
        start, images = pending.get()
        stop = min(start + args.batch_size, total)
        for branch_index, branch in enumerate(BRANCHES):
            cls, patches = embedder.embed_tokens(
                to_backbone_input(images[branch].to(device))
            )
            if patches.shape[1] != token_count:
                raise RuntimeError(
                    f"{branch} produced {patches.shape[1]} tokens, "
                    f"expected {token_count}"
                )
            tokens[start:stop, branch_index] = (
                patches.cpu().numpy().astype(np.float16)
            )
            cls_out[start:stop, branch_index] = (
                cls.cpu().numpy().astype(np.float16)
            )
        if batch_index % 20 == 0 or stop == total:
            elapsed = time.perf_counter() - started
            rate = (stop - start_row) / max(elapsed, 1e-6)
            print(f"{args.condition}: {stop}/{total} ({rate:.2f} rows/s)", flush=True)

    pool.shutdown(wait=True)
    thread.join(timeout=1.0)
    tokens.flush()
    cls_out.flush()
    meta = {
        "data": str(data_path.relative_to(_ROOT)),
        "condition": args.condition,
        "rows": int(total),
        "branches": list(BRANCHES),
        "image_size": args.image_size,
        "patch_grid": [patch_grid, patch_grid],
        "tokens_per_branch": token_count,
        "hidden_size": hidden,
        "storage_dtype": "float16",
        "token_file_gib": round(
            tokens.nbytes / 1024**3, 3
        ),
        "length": length,
        **profile,
        "complete": True,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    embedder.close()
    print(f"wrote {token_path} ({meta['token_file_gib']:.2f} GiB)")


if __name__ == "__main__":
    main()

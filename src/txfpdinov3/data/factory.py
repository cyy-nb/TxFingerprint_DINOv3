"""Open a dataset split without caring whether it is LMDB or HDF5."""

from __future__ import annotations

from pathlib import Path

from .hdf5_dataset import TorchSigHDF5Split
from .lmdb_dataset import Sig53LMDB
from .protocol import IQSplit


def open_split(path: str | Path, class_names: tuple[str, ...] | None = None) -> IQSplit:
    root = Path(path)
    if (root / "data.h5").is_file():
        return TorchSigHDF5Split(root, class_names=class_names)
    return Sig53LMDB(root, class_names=class_names) if class_names is not None else Sig53LMDB(root)

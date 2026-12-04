"""Common interface implemented by LMDB and TorchSig HDF5 splits."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Protocol

import numpy as np


class IQSplit(Protocol):
    """Minimal split interface used by manifests, EDA and feature extraction."""

    path: Path
    class_names: tuple[str, ...]

    def __len__(self) -> int: ...

    def read_iq(self, index: int) -> np.ndarray: ...

    def read_label(self, index: int) -> tuple[int, float]: ...

    def read_batch(self, indices: list[int]) -> np.ndarray: ...

    def class_name(self, class_index: int) -> str: ...

    def iter_labels(self, limit: int | None = None) -> Iterator: ...

    def close(self) -> None: ...

    def __enter__(self) -> "IQSplit": ...

    def __exit__(self, *_: object) -> None: ...

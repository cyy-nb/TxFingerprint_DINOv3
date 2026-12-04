"""Reader for the legacy Sig53 LMDB layout used by TorchSig."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import lmdb
import numpy as np

from txfpdinov3.constants import LMDB_DATA_DB, LMDB_LABEL_DB, SIG53_CLASSES


@dataclass(frozen=True)
class Sig53Record:
    index: int
    class_index: int
    class_name: str
    snr: float


def _decode_index(key: bytes) -> int:
    try:
        value = pickle.loads(key)
        if isinstance(value, (int, np.integer)):
            return int(value)
    except Exception:
        pass
    try:
        return int.from_bytes(key, byteorder="little", signed=False)
    except Exception:
        return int(key.decode("ascii"))


def _decode_label(value: bytes) -> tuple[int, float]:
    label = pickle.loads(value)
    if isinstance(label, dict):
        class_index = label.get("class_index", label.get("modulation", label.get("class")))
        snr = label.get("snr", float("nan"))
        return int(class_index), float(snr)
    if isinstance(label, np.ndarray):
        label = label.tolist()
    if isinstance(label, (tuple, list)):
        class_index = int(label[0])
        snr = float(label[1]) if len(label) > 1 else float("nan")
        return class_index, snr
    return int(label), float("nan")


def _as_complex_iq(value: object) -> np.ndarray:
    if isinstance(value, dict):
        for key in ("iq", "data", "samples", "signal"):
            if key in value:
                value = value[key]
                break
    array = np.asarray(value)
    if array.ndim == 2 and array.shape[-1] == 2 and not np.iscomplexobj(array):
        array = array[..., 0] + 1j * array[..., 1]
    array = np.asarray(array, dtype=np.complex64).reshape(-1)
    return array


class Sig53LMDB:
    """Index-addressable Sig53 LMDB split.

    The official legacy Sig53 archive stores one LMDB environment per split with
    two named databases: ``data`` (pickled complex IQ vectors) and ``label``
    (pickled ``(class_index, snr)`` tuples).
    """

    def __init__(self, path: str | Path, class_names: tuple[str, ...] = SIG53_CLASSES):
        self.path = Path(path)
        if not self.path.is_dir():
            raise FileNotFoundError(f"Sig53 LMDB split not found: {self.path}")
        self.class_names = class_names
        self.env = lmdb.open(
            str(self.path),
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=128,
            max_dbs=2,
        )
        self.data_db = self.env.open_db(LMDB_DATA_DB)
        self.label_db = self.env.open_db(LMDB_LABEL_DB)
        with self.env.begin(db=self.data_db) as txn:
            data_entries = txn.stat()["entries"]
        with self.env.begin(db=self.label_db) as txn:
            label_entries = txn.stat()["entries"]
        if data_entries != label_entries:
            raise ValueError(
                f"LMDB data/label entry mismatch in {self.path}: {data_entries} vs {label_entries}"
            )
        self.length = data_entries

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[np.ndarray, int, float]:
        return self.read_iq(index), *self.read_label(index)

    def close(self) -> None:
        self.env.close()

    def __enter__(self) -> "Sig53LMDB":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def read_iq(self, index: int) -> np.ndarray:
        encoded = pickle.dumps(int(index))
        with self.env.begin(db=self.data_db) as txn:
            value = txn.get(encoded)
        if value is None:
            raise IndexError(f"Sample {index} not found in {self.path}")
        return _as_complex_iq(pickle.loads(value))

    def read_label(self, index: int) -> tuple[int, float]:
        encoded = pickle.dumps(int(index))
        with self.env.begin(db=self.label_db) as txn:
            value = txn.get(encoded)
        if value is None:
            raise IndexError(f"Sample {index} not found in {self.path}")
        return _decode_label(value)

    def read_batch(self, indices: list[int]) -> np.ndarray:
        keys = [pickle.dumps(int(index)) for index in indices]
        with self.env.begin(db=self.data_db) as txn:
            values = [txn.get(key) for key in keys]
        if any(value is None for value in values):
            missing = [index for index, value in zip(indices, values) if value is None]
            raise IndexError(f"Samples not found in {self.path}: {missing[:5]}")
        vectors = [_as_complex_iq(pickle.loads(value)) for value in values]
        lengths = {len(vector) for vector in vectors}
        if len(lengths) != 1:
            raise ValueError(f"Batch contains mixed IQ lengths: {sorted(lengths)}")
        return np.stack(vectors)

    def class_name(self, class_index: int) -> str:
        if 0 <= class_index < len(self.class_names):
            return self.class_names[class_index]
        return f"class_{class_index}"

    def iter_labels(self, limit: int | None = None) -> Iterator[Sig53Record]:
        remaining = self.length if limit is None else min(limit, self.length)
        with self.env.begin(db=self.label_db) as txn:
            cursor = txn.cursor()
            for position, (key, value) in enumerate(cursor):
                if position >= remaining:
                    break
                index = _decode_index(key)
                class_index, snr = _decode_label(value)
                yield Sig53Record(
                    index=index,
                    class_index=class_index,
                    class_name=self.class_name(class_index),
                    snr=snr,
                )

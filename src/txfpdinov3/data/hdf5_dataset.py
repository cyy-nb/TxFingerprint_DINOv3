"""Reader for TorchSig 2.2 object-per-record HDF5 datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np
import yaml

from txfpdinov3.constants import SIG53_CLASSES

from .lmdb_dataset import Sig53Record


def _decode_id(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.ndarray):
        return _decode_id(value.reshape(-1)[0])
    return str(value)


def _text(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.ndarray):
        return _text(value.reshape(-1)[0])
    return str(value)


def _decode_metadata_value(value: object) -> object:
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.ndarray):
        flat = value.reshape(-1)
        if flat.size == 1:
            return _decode_metadata_value(flat[0])
        return [_decode_metadata_value(item) for item in flat]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _class_names_from_metadata(path: Path) -> tuple[str, ...] | None:
    label_map = path / "label_map.json"
    if label_map.is_file():
        with label_map.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        names = payload.get("class_names")
        if names:
            return tuple(str(name) for name in names)
        mapping = payload.get("class_index_to_name")
        if mapping:
            return tuple(str(mapping[str(index)]) for index in range(len(mapping)))

    info = path / "dataset_info.yaml"
    if info.is_file():
        with info.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
        names = (payload.get("dataset_metadata") or {}).get("class_names")
        if names:
            return tuple(str(name) for name in names)
    return None


class TorchSigHDF5Split:
    """Index-addressable split written by ``torchsig.utils.writer.DatasetCreator``.

    TorchSig stores one HDF5 group ``metadata/<signal_id>`` per sample. This
    reader exposes the same small interface as :class:`Sig53LMDB`, with
    ``class_index`` and ``snr_db`` resolved from the signal metadata.
    """

    def __init__(self, path: str | Path, class_names: tuple[str, ...] | None = None):
        self.path = Path(path)
        self.datapath = self.path / "data.h5"
        if not self.datapath.is_file():
            raise FileNotFoundError(f"TorchSig HDF5 file not found: {self.datapath}")

        discovered = _class_names_from_metadata(self.path)
        if class_names is not None and discovered is not None and tuple(class_names) != discovered:
            raise ValueError(
                f"Configured class order for {self.path} does not match label_map.json: "
                f"{tuple(class_names)} vs {discovered}"
            )
        if class_names is None:
            class_names = discovered
        if class_names is None:
            class_names = SIG53_CLASSES
        self.class_names = tuple(str(name) for name in class_names)
        self._file: h5py.File | None = None
        self._len_cache: int | None = None

    def __len__(self) -> int:
        if self._len_cache is None:
            with h5py.File(self.datapath, "r", locking=False) as handle:
                self._len_cache = len(handle["index"])
        return self._len_cache

    @property
    def iq_length(self) -> int:
        if len(self) == 0:
            return 0
        handle = self._ensure_open()
        signal_id = _decode_id(handle["index"]["0"][()])
        return int(handle["data"][signal_id].shape[0])

    def _ensure_open(self) -> h5py.File:
        if self._file is None:
            self._file = h5py.File(self.datapath, "r", locking=False)
        return self._file

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "TorchSigHDF5Split":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _signal_id(self, index: int) -> str:
        if not 0 <= index < len(self):
            raise IndexError(f"Index {index} is out of bounds for {self.path}")
        return _decode_id(self._ensure_open()["index"][str(index)][()])

    def _metadata_value(self, signal_id: str, key: str) -> object:
        """Resolve a metadata field through the local -> parent chain."""
        handle = self._ensure_open()
        current: str | None = signal_id
        visited: set[str] = set()
        while current is not None and current not in visited:
            visited.add(current)
            group = handle["metadata"].get(current)
            if group is None:
                break
            if key in group:
                return group[key][()]
            current = _text(group["parent_metadata_id"][()]) if "parent_metadata_id" in group else None
        return None

    def _component_ids(self, signal_id: str) -> list[str]:
        group = self._ensure_open()["component_signals"]
        if signal_id not in group:
            return []
        values = np.atleast_1d(group[signal_id][()])
        return [_decode_id(value) for value in values]

    def _resolve_label(self, signal_id: str) -> tuple[int, float]:
        components = self._component_ids(signal_id)
        if len(components) > 1:
            raise ValueError(
                f"Sample {signal_id} in {self.path} contains {len(components)} component signals; "
                "this AMR pipeline expects one signal per sample."
            )
        target = components[0] if components else signal_id
        raw_index = self._metadata_value(target, "class_index")
        if raw_index is None:
            class_name = _text(self._metadata_value(target, "class_name"))
            if class_name is not None and class_name in self.class_names:
                raw_index = self.class_names.index(class_name)
        class_index = -1 if raw_index is None else int(raw_index)
        raw_snr = self._metadata_value(target, "snr_db")
        snr = float("nan") if raw_snr is None else float(raw_snr)
        return class_index, snr

    def read_iq(self, index: int) -> np.ndarray:
        signal_id = self._signal_id(index)
        data = self._ensure_open()["data"][signal_id][()]
        return np.asarray(data, dtype=np.complex64).reshape(-1)

    def read_label(self, index: int) -> tuple[int, float]:
        signal_id = self._signal_id(index)
        return self._resolve_label(signal_id)

    def read_metadata(self, index: int, key: str) -> object:
        """Read one metadata field, resolving component and parent overrides."""
        signal_id = self._signal_id(index)
        components = self._component_ids(signal_id)
        target = components[0] if components else signal_id
        return _decode_metadata_value(self._metadata_value(target, key))

    def __getitem__(self, index: int) -> tuple[np.ndarray, int, float]:
        return self.read_iq(index), *self.read_label(index)

    def read_batch(self, indices: list[int]) -> np.ndarray:
        if not indices:
            return np.empty((0, self.iq_length), dtype=np.complex64)
        handle = self._ensure_open()
        signal_ids = [self._signal_id(index) for index in indices]
        vectors = [np.asarray(handle["data"][signal_id][()], dtype=np.complex64).reshape(-1) for signal_id in signal_ids]
        lengths = {len(vector) for vector in vectors}
        if len(lengths) != 1:
            raise ValueError(f"Batch contains mixed IQ lengths: {sorted(lengths)}")
        return np.stack(vectors)

    def class_name(self, class_index: int) -> str:
        if 0 <= class_index < len(self.class_names):
            return self.class_names[class_index]
        return f"class_{class_index}"

    def iter_labels(self, limit: int | None = None) -> Iterator[Sig53Record]:
        count = len(self) if limit is None else min(limit, len(self))
        handle = self._ensure_open()
        index_group = handle["index"]
        for position in range(count):
            signal_id = _decode_id(index_group[str(position)][()])
            class_index, snr = self._resolve_label(signal_id)
            yield Sig53Record(
                index=position,
                class_index=class_index,
                class_name=self.class_name(class_index),
                snr=snr,
            )

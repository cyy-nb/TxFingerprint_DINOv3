"""The dataset contract rejects malformed source-pool provenance."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_validator():
    path = ROOT / "skills/rf-fingerprint-contracts/scripts/validate.py"
    spec = importlib.util.spec_from_file_location("rf_contract_validator", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PoolProvenanceContractTests(unittest.TestCase):
    def test_malformed_source_pool_digest_is_rejected(self) -> None:
        validator = load_validator()
        contract = validator.load_contract()
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            path = Path(temporary) / "bad.h5"
            with h5py.File(path, "w") as handle:
                handle.attrs["source_pool_sha256"] = "not-a-hash"
            errors = validator.check_dataset(path, contract)
            self.assertIn(
                "source_pool_sha256 must be 64 lowercase hexadecimal characters",
                errors,
            )


if __name__ == "__main__":
    unittest.main()

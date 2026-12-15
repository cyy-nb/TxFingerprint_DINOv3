"""Pool-capacity and provenance checks for the synthesis wrapper."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "skills/rf-signal-synthesis/scripts/run.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("rf_synthesis_runner", RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def namespace(**values):
    defaults = {
        "pool": None,
        "pool_scenes": None,
        "scenes": 10,
        "modulation": "qpsk",
        "fresh": False,
        "force": False,
    }
    defaults.update(values)
    return type("Args", (), defaults)()


class PoolGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = load_runner()

    def test_pool_capacity_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            pool = Path(temporary) / "pool.h5"
            with h5py.File(pool, "w") as handle:
                handle.create_dataset("iq", data=np.zeros((10, 4096), dtype=np.complex64))
            with self.assertRaisesRegex(SystemExit, "has 10 waveforms, requested 20"):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.runner.build_pool(namespace(pool=str(pool), pool_scenes=20))

    def test_require_pool_reports_insufficient_unique_waveforms(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            pool = Path(temporary) / "pool.h5"
            with h5py.File(pool, "w") as handle:
                handle.create_dataset("iq", data=np.zeros((10, 4096), dtype=np.complex64))
            with self.assertRaisesRegex(SystemExit, "source pool has 10 unique"):
                self.runner.require_pool(pool, 20)

    def test_existing_matching_pool_is_not_silently_reused(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            pool = Path(temporary) / "old.h5"
            with h5py.File(pool, "w") as handle:
                handle.create_dataset("iq", data=np.zeros((10, 4096), dtype=np.complex64))
            before = pool.read_bytes()
            with self.assertRaisesRegex(SystemExit, "choose a new --pool path"):
                self.runner.build_pool(namespace(pool=str(pool)))
            self.assertEqual(pool.read_bytes(), before)

    def test_pool_digest_is_stable_and_content_sensitive(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            first = Path(temporary) / "first.h5"
            second = Path(temporary) / "second.h5"
            values = np.arange(8, dtype=np.complex64).reshape(2, 4)
            with h5py.File(first, "w") as handle:
                handle.create_dataset("iq", data=values)
            with h5py.File(second, "w") as handle:
                handle.create_dataset("iq", data=values)
            self.assertEqual(self.runner.pool_digest(first), self.runner.pool_digest(second))
            with h5py.File(second, "w") as handle:
                handle.create_dataset("iq", data=values + 1)
            self.assertNotEqual(self.runner.pool_digest(first), self.runner.pool_digest(second))

    def test_pool_sidecar_hash_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            pool = Path(temporary) / "pool.h5"
            with h5py.File(pool, "w") as handle:
                handle.create_dataset("iq", data=np.zeros((2, 4), dtype=np.complex64))
            pool.with_suffix(".json").write_text('{"waveform_sha256": "' + "0" * 64 + '"}', encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "checksum does not match"):
                self.runner.pool_provenance(pool)

    def test_pool_sidecar_must_be_valid_json(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            pool = Path(temporary) / "pool.h5"
            with h5py.File(pool, "w") as handle:
                handle.create_dataset("iq", data=np.zeros((2, 4), dtype=np.complex64))
            pool.with_suffix(".json").write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "cannot read source pool metadata"):
                self.runner.pool_provenance(pool)

    def test_fresh_pool_does_not_pass_a_base_pool(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            pool = Path(temporary) / "independent.h5"
            args = namespace(
                pool=str(pool),
                pool_scenes=20,
                scenes=20,
                fresh=True,
                pool_seed=20261128,
            )
            with mock.patch.object(self.runner, "run") as run, mock.patch.object(self.runner, "pool_provenance"):
                self.runner.build_pool(args)
            command = run.call_args.args[1]
            self.assertIn("--fresh", command)
            self.assertNotIn("--base", command)
            self.assertEqual(
                command[command.index("--modulation") + 1],
                "qpsk",
            )
            self.assertEqual(command[command.index("--count") + 1], "20")

    def test_dataset_records_source_pool_digest(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            pool = Path(temporary) / "pool.h5"
            dataset = Path(temporary) / "custom.h5"
            with h5py.File(pool, "w") as handle:
                handle.create_dataset("iq", data=np.zeros((10, 4096), dtype=np.complex64))
            args = type(
                "Args",
                (),
                {
                    "dataset": str(dataset),
                    "pool": str(pool),
                    "scenes": 10,
                    "length": 2048,
                    "snr_db": 10.0,
                    "tau_rms_us": 5.0,
                    "taps": 20,
                    "k_dbs": "0,6,12",
                    "profile": None,
                    "modulation": "qpsk",
                    "dataset_seed": 20261122,
                    "force": False,
                },
            )()
            with (
                mock.patch.object(self.runner, "run") as run,
                mock.patch.object(self.runner, "pool_provenance", return_value="a" * 64),
            ):
                self.runner.build_dataset(args)
            generation = run.call_args_list[0].args[1]
            self.assertEqual(
                generation[generation.index("--source-pool-sha256") + 1],
                "a" * 64,
            )

    def test_generation_cannot_fall_back_to_a_legacy_base_pool(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            args = namespace(
                pool=str(Path(temporary) / "new.h5"),
                fresh=False,
                pool_seed=123,
            )
            with mock.patch.object(self.runner, "run") as run, mock.patch.object(self.runner, "pool_provenance"):
                self.runner.build_pool(args)
            command = run.call_args.args[1]
            self.assertIn("--fresh", command)
            self.assertNotIn("--base", command)

    def test_real_pool_generation_is_fresh_without_an_original_pool(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            environment = {**os.environ, "RFFI_PROJECT_ROOT": str(ROOT)}
            pools = []
            for index in range(2):
                pool = Path(temporary) / f"fresh_{index}.h5"
                completed = subprocess.run(
                    [sys.executable, str(RUNNER), "pool", "--scenes", "4", "--pool", str(pool), "--pool-seed", "123"],
                    cwd=ROOT,
                    env=environment,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=60,
                )
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                with h5py.File(pool, "r") as handle:
                    self.assertEqual(handle["iq"].shape, (4, 4096))
                    self.assertEqual(handle.attrs["generation_mode"], "fresh")
                    self.assertEqual(handle.attrs["retained_original"], 0)
                    self.assertEqual(handle.attrs["generated_new"], 4)
                    self.assertEqual(handle.attrs["source_pool"], "")
                metadata = json.loads(pool.with_suffix(".json").read_text(encoding="utf-8"))
                self.assertIsNone(metadata["source"])
                pools.append(pool)
            self.assertEqual(self.runner.pool_digest(pools[0]), self.runner.pool_digest(pools[1]))

    def test_real_bpsk_pool_records_selected_modulation(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            environment = {**os.environ, "RFFI_PROJECT_ROOT": str(ROOT)}
            pool = Path(temporary) / "bpsk.h5"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(RUNNER),
                    "pool",
                    "--scenes",
                    "3",
                    "--modulation",
                    "bpsk",
                    "--pool",
                    str(pool),
                    "--pool-seed",
                    "123",
                ],
                cwd=ROOT,
                env=environment,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            with h5py.File(pool, "r") as handle:
                self.assertEqual(handle["iq"].shape, (3, 4096))
                self.assertEqual(handle.attrs["modulation"], "bpsk")
            metadata = json.loads(pool.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["modulation"], "bpsk")
            self.assertEqual(metadata["symbol_count"], 2)

    def test_dataset_records_pool_modulation(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            pool = Path(temporary) / "bpsk_source.h5"
            dataset = Path(temporary) / "bpsk_dataset.h5"
            rng = np.random.default_rng(123)
            waveforms = rng.standard_normal((1, 4096)) + 1j * rng.standard_normal((1, 4096))
            waveforms = (waveforms / np.sqrt(np.mean(np.abs(waveforms) ** 2))).astype(np.complex64)
            with h5py.File(pool, "w") as handle:
                handle.create_dataset("iq", data=waveforms)
                handle.attrs["modulation"] = "bpsk"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/tx_fingerprint/01_generate_dataset.py"),
                    "--clean",
                    str(pool),
                    "--modulation",
                    "bpsk",
                    "--scenes",
                    "1",
                    "--out",
                    str(dataset),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            with h5py.File(dataset, "r") as handle:
                self.assertEqual(handle.attrs["modulation"], "bpsk")
                self.assertEqual(handle["iq"].shape[0], 35)
            metadata = json.loads(dataset.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["modulation"], "bpsk")
            self.assertEqual(metadata["source_pool"]["modulation"], "bpsk")


if __name__ == "__main__":
    unittest.main()

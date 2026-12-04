"""Small regression tests for the transmitter-fingerprint pipeline."""

from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path

import lmdb
import numpy as np
import h5py
import torch

TEMPORARY_ROOT = Path(__file__).resolve().parents[1] / "work" / "test_tmp"

from txfpdinov3.data.hdf5_dataset import TorchSigHDF5Split
from txfpdinov3.data.lmdb_dataset import Sig53LMDB
from txfpdinov3.data.manifest import summarize
from txfpdinov3.data.tx_fp_images import make_tx_fp_images
from txfpdinov3.evaluation.metrics import evaluate_predictions
from txfpdinov3.models.dinov3 import DinoV3Embedder


class TxFingerprintCoreTests(unittest.TestCase):
    def test_lmdb_roundtrip(self) -> None:
        TEMPORARY_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMPORARY_ROOT) as temporary:
            path = Path(temporary) / "split"
            path.mkdir()
            env = lmdb.open(str(path), map_size=1 << 24, max_dbs=2)
            data_db = env.open_db(b"data")
            label_db = env.open_db(b"label")
            with env.begin(write=True) as transaction:
                for index in range(4):
                    iq = np.ones(64, dtype=np.complex64) * (1.0 + 0.1j * index)
                    transaction.put(pickle.dumps(index), pickle.dumps(iq), db=data_db)
                    transaction.put(pickle.dumps(index), pickle.dumps((index, -10.0)), db=label_db)
            env.close()

            with Sig53LMDB(path) as dataset:
                self.assertEqual(len(dataset), 4)
                iq, class_index, snr = dataset[2]
                self.assertEqual(iq.dtype, np.complex64)
                self.assertEqual(iq.shape, (64,))
                self.assertEqual(class_index, 2)
                self.assertEqual(snr, -10.0)
                self.assertEqual(dataset.class_name(2), "4pam")
                self.assertEqual(dataset.read_batch([0, 1, 2, 3]).shape, (4, 64))

    def test_hdf5_roundtrip(self) -> None:
        TEMPORARY_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMPORARY_ROOT) as temporary:
            path = Path(temporary) / "train"
            path.mkdir()
            with h5py.File(path / "data.h5", "w") as handle:
                handle.create_group("data")
                handle.create_group("metadata")
                handle.create_group("index")
                handle.create_group("component_signals")
                for index in range(3):
                    signal_id = str(index)
                    iq = (np.arange(32, dtype=np.float32) + 1j * index).astype(np.complex64)
                    handle["data"].create_dataset(signal_id, data=iq)
                    metadata = handle["metadata"].create_group(signal_id)
                    metadata.create_dataset("class_index", data=index)
                    metadata.create_dataset("snr_db", data=float(index - 1))
                    metadata.create_dataset("device_id", data=index)
                    metadata.create_dataset("base_index", data=100 + index)
                    handle["index"].create_dataset(str(index), data=signal_id)
            (path / "label_map.json").write_text(
                '{"class_names": ["bpsk", "qpsk", "16qam"]}', encoding="utf-8"
            )

            with TorchSigHDF5Split(path) as dataset:
                self.assertEqual(len(dataset), 3)
                iq, class_index, snr = dataset[2]
                self.assertEqual(iq.dtype, np.complex64)
                self.assertEqual(iq.shape, (32,))
                self.assertEqual(class_index, 2)
                self.assertEqual(snr, 1.0)
                self.assertEqual(dataset.class_name(2), "16qam")
                self.assertEqual(int(dataset.read_metadata(2, "device_id")), 2)
                self.assertEqual(int(dataset.read_metadata(2, "base_index")), 102)
                self.assertEqual(dataset.read_batch([0, 1, 2]).shape, (3, 32))
                records = list(dataset.iter_labels())
                self.assertEqual([record.class_name for record in records], ["bpsk", "qpsk", "16qam"])

                summary = summarize({"train": records}, class_names=dataset.class_names)
                self.assertEqual(list(summary["splits"]["train"]["class_counts"]), ["bpsk", "qpsk", "16qam"])

    def test_fused_constellation_iq_is_one_three_channel_image(self) -> None:
        rng = np.random.default_rng(0)
        iq = torch.from_numpy(
            (rng.standard_normal((2, 2048)) + 1j * rng.standard_normal((2, 2048))).astype(
                np.complex64
            )
        )
        image = make_tx_fp_images(iq, "constellation_iq", image_size=448)
        self.assertEqual(tuple(image.shape), (2, 3, 448, 448))
        self.assertTrue(torch.isfinite(image).all())
        self.assertGreaterEqual(float(image.min()), 0.0)
        self.assertLessEqual(float(image.max()), 1.0)

    def test_patch_mean_skips_register_tokens(self) -> None:
        """The cached patch mean must average patches only, not registers."""

        class Config:
            hidden_size = 3
            num_register_tokens = 2

        class Model:
            config = Config()

            def __call__(self, pixel_values):
                del pixel_values
                hidden = torch.tensor(
                    [[[10.0, 10.0, 10.0], [20.0, 20.0, 20.0],
                      [30.0, 30.0, 30.0], [1.0, 1.0, 1.0],
                      [3.0, 3.0, 3.0]]]
                )
                return type("Output", (), {"last_hidden_state": hidden})()

        embedder = object.__new__(DinoV3Embedder)
        embedder.model = Model()
        embedder.device = torch.device("cpu")
        embedder.amp = False
        embedder.hidden_size = 3
        cls, patch_mean = embedder.embed(torch.zeros(1, 3, 2, 2))
        torch.testing.assert_close(cls, torch.tensor([[10.0, 10.0, 10.0]]))
        torch.testing.assert_close(patch_mean, torch.tensor([[2.0, 2.0, 2.0]]))

    def test_single_plane_branches_are_grayscale_and_distinct(self) -> None:
        rng = np.random.default_rng(9)
        iq = torch.from_numpy(
            (rng.standard_normal((2, 2048)) + 1j * rng.standard_normal((2, 2048))).astype(
                np.complex64
            )
        )
        i_img = make_tx_fp_images(iq, "i_only", image_size=64)
        q_img = make_tx_fp_images(iq, "q_only", image_size=64)
        self.assertEqual(tuple(i_img.shape), (2, 3, 64, 64))
        torch.testing.assert_close(i_img[:, 0], i_img[:, 1])
        torch.testing.assert_close(i_img[:, 0], i_img[:, 2])
        torch.testing.assert_close(q_img[:, 0], q_img[:, 1])
        self.assertFalse(torch.allclose(i_img[:, 0], q_img[:, 0]))

    def test_metrics(self) -> None:
        metrics = evaluate_predictions(
            np.array([0, 1, 2, 0]),
            np.array([0, 2, 2, 1]),
            np.array([-10.0, -10.0, 0.0, 0.0]),
            class_names=["a", "b", "c"],
        )
        self.assertEqual(metrics["samples"], 4)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertIn("-10", metrics["per_snr"])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import subprocess
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RENDER = ROOT / "skills" / "rf-iq-imaging" / "scripts" / "render.py"
CONDITIONS = ("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12")


class IQImagingConditionTests(unittest.TestCase):
    def test_all_image_types_export_grayscale_or_color_without_changing_input(self) -> None:
        import torch
        from PIL import Image

        spec = importlib.util.spec_from_file_location("imaging_render", RENDER)
        renderer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(renderer)
        generator = torch.Generator().manual_seed(19)
        iq = torch.complex(torch.randn(1, 2048, generator=generator), torch.randn(1, 2048, generator=generator))
        with tempfile.TemporaryDirectory(dir=ROOT / "output") as temporary:
            for representation in renderer.REPRESENTATIONS:
                image = renderer.make_tx_fp_images(iq, representation, image_size=64)[0]
                original = image.clone()
                for mode in ("grayscale", "color"):
                    with self.subTest(representation=representation, color_mode=mode):
                        target = Path(temporary) / f"{representation}_{mode}.png"
                        renderer.to_png(image, target, mode)
                        with Image.open(target) as preview:
                            self.assertEqual(preview.mode, "RGB")
                            pixels = np.asarray(preview)
                        same_channels = np.array_equal(pixels[..., 0], pixels[..., 1]) and np.array_equal(
                            pixels[..., 1], pixels[..., 2]
                        )
                        self.assertEqual(same_channels, mode == "grayscale")
                        self.assertGreater(float(pixels.std()), 0)
                self.assertTrue(torch.equal(image, original))

    def test_export_names_identify_scene_and_variant(self) -> None:
        variants = (
            "all_on",
            "without_iq_amplitude",
            "without_iq_phase",
            "without_dc_offset",
            "without_cfo",
            "without_phase_noise",
            "without_nonlinear_amplifier",
        )
        with tempfile.TemporaryDirectory(dir=ROOT / "output") as temporary:
            root = Path(temporary)
            dataset = root / "precise.h5"
            iq = np.zeros((len(variants), 2048), dtype=np.complex64)
            with h5py.File(dataset, "w") as handle:
                handle.create_dataset("iq", data=iq)
                handle.create_dataset("condition", data=np.asarray(["awgn"] * len(variants), dtype="S"))
                handle.create_dataset("scene_id", data=np.zeros(len(variants), dtype=np.int32))
                handle.create_dataset("variant", data=np.asarray(variants, dtype="S32"))

            output = root / "images"
            command = [
                sys.executable,
                str(RENDER),
                "export",
                "--data",
                str(dataset),
                "--condition",
                "awgn",
                "--rows",
                *(str(index) for index in range(len(variants))),
                "--representation",
                "raw_iq",
                "--image-size",
                "64",
                "--out-dir",
                str(output),
                "--prefix",
                "preview",
            ]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
            expected = {f"preview_scene0000_{variant}.png" for variant in variants}
            self.assertEqual({path.name for path in output.glob("*.png")}, expected)

    def test_all_condition_export_creates_one_grouped_file_per_condition(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "output") as temporary:
            root = Path(temporary)
            dataset = root / "conditions.h5"
            rows = len(CONDITIONS)
            iq = np.zeros((rows, 2048), dtype=np.complex64)
            iq[:, 0] = np.asarray((0.1, 0.2, 0.3, 0.4, 0.5), dtype=np.complex64)
            with h5py.File(dataset, "w") as handle:
                handle.create_dataset("iq", data=iq)
                handle.create_dataset("condition", data=np.asarray(CONDITIONS, dtype="S"))

            output = root / "images"
            command = [
                sys.executable,
                str(RENDER),
                "export",
                "--data",
                str(dataset),
                "--condition",
                "all",
                "--rows",
                "0",
                "--representation",
                "raw_iq",
                "--out-dir",
                str(output),
                "--prefix",
                "scene",
            ]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
            expected = {f"scene_{condition}_0000.png" for condition in CONDITIONS}
            self.assertEqual({path.name for path in output.glob("*.png")}, expected)
            self.assertTrue(all(path.stat().st_size > 0 for path in output.glob("*.png")))


if __name__ == "__main__":
    unittest.main()

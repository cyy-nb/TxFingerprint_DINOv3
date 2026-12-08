"""Regression tests for configurable impairment strengths."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from txfpdinov3.data.transmitter_profiles import (  # noqa: E402
    DEFAULT_IMPAIRMENTS,
    DEFAULT_PROFILE_ID,
    load_profile,
    profile_metadata,
)


class TransmitterProfileTests(unittest.TestCase):
    def test_nominal_profile_matches_published_parameters(self) -> None:
        payload = json.loads(
            (ROOT / "configs/transmitter_profiles/qpsk_nominal_v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(payload["profile_id"], DEFAULT_PROFILE_ID)
        self.assertEqual(payload["impairments"], DEFAULT_IMPAIRMENTS)

    def test_profile_can_change_values_without_changing_schema(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            path = Path(temporary) / "custom.json"
            values = dict(DEFAULT_IMPAIRMENTS)
            values["carrier_frequency_offset_hz"] = 126.0
            path.write_text(
                json.dumps(
                    {"profile_id": "qpsk_custom_test_v1", "impairments": values}
                ),
                encoding="utf-8",
            )
            profile = load_profile(path)
            metadata = profile_metadata(profile)
            self.assertEqual(metadata["profile_id"], "qpsk_custom_test_v1")
            self.assertEqual(
                metadata["transmitter"]["carrier_frequency_offset_hz"], 126.0
            )
            self.assertEqual(len(metadata["transmitter"]), 9)
            self.assertEqual(len(profile["profile_sha256"]), 64)

    def test_profile_rejects_extra_or_missing_keys(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            path = Path(temporary) / "bad.json"
            values = dict(DEFAULT_IMPAIRMENTS)
            values["seventh_fingerprint"] = 1.0
            path.write_text(
                json.dumps({"profile_id": "bad", "impairments": values}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unknown impairment keys"):
                load_profile(path)

            values = dict(DEFAULT_IMPAIRMENTS)
            values.pop("am_pm_deg")
            path.write_text(
                json.dumps({"profile_id": "bad", "impairments": values}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "missing impairment keys"):
                load_profile(path)

    def test_profile_hash_changes_with_strength(self) -> None:
        nominal = load_profile(
            ROOT / "configs/transmitter_profiles/qpsk_nominal_v1.json"
        )
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            path = Path(temporary) / "custom.json"
            values = dict(DEFAULT_IMPAIRMENTS)
            values["carrier_frequency_offset_hz"] = 126.0
            path.write_text(
                json.dumps(
                    {"profile_id": "qpsk_custom_test_v1", "impairments": values}
                ),
                encoding="utf-8",
            )
            changed = load_profile(path)
            self.assertNotEqual(
                nominal["profile_sha256"], changed["profile_sha256"]
            )


if __name__ == "__main__":
    unittest.main()

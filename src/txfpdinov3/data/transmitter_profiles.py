"""Load named transmitter-impairment profiles without changing the design matrix.

The profile controls only the physical severity of the six canonical
impairments. Feature names, variant names, channel conditions and the paired
detection protocol remain fixed by ``rf-fingerprint-contracts``.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

from txfpdinov3.data.impairments import ImpairmentProfile

DEFAULT_PROFILE_ID = "qpsk_nominal_v1"
DEFAULT_IMPAIRMENTS = {
    "iq_amplitude_db": 0.9,
    "iq_phase_deg": 3.0,
    "dc_offset_db": -22.0,
    "dc_offset_phase_rad": 2.25,
    "phase_noise_deg": 6.0,
    "carrier_frequency_offset_hz": 63.0,
    "pa_backoff_db": 2.0,
    "am_pm_deg": 3.0,
}
ALLOWED_KEYS = frozenset(DEFAULT_IMPAIRMENTS)


def _validate_values(values: dict[str, Any], source: str) -> dict[str, float]:
    unknown = sorted(set(values) - ALLOWED_KEYS)
    if unknown:
        raise ValueError(
            f"{source}: unknown impairment keys {unknown}; allowed keys are "
            f"{sorted(ALLOWED_KEYS)}"
        )
    missing = sorted(ALLOWED_KEYS - set(values))
    if missing:
        raise ValueError(f"{source}: missing impairment keys {missing}")
    converted = {name: float(values[name]) for name in DEFAULT_IMPAIRMENTS}
    if converted["iq_amplitude_db"] < 0.0:
        raise ValueError(f"{source}: iq_amplitude_db must be >= 0 dB")
    if converted["dc_offset_db"] > 0.0:
        raise ValueError(f"{source}: dc_offset_db must be <= 0 dB")
    for name in ("iq_phase_deg", "phase_noise_deg", "am_pm_deg"):
        if converted[name] < 0.0:
            raise ValueError(f"{source}: {name} must be >= 0")
    if converted["carrier_frequency_offset_hz"] < 0.0:
        raise ValueError(f"{source}: carrier_frequency_offset_hz must be >= 0 Hz")
    if converted["pa_backoff_db"] > 60.0:
        raise ValueError(f"{source}: pa_backoff_db must be <= 60 dB")
    return converted


def load_profile(path: Path | str) -> dict[str, Any]:
    """Read and validate one versioned profile JSON file."""
    profile_path = Path(path)
    try:
        payload = json.loads(profile_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read transmitter profile {profile_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in transmitter profile {profile_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"{profile_path}: profile root must be a JSON object")
    profile_id = payload.get("profile_id")
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise ValueError(f"{profile_path}: profile_id must be a non-empty string")
    values = payload.get("impairments")
    if not isinstance(values, dict):
        raise ValueError(f"{profile_path}: impairments must be a JSON object")
    canonical = _validate_values(values, str(profile_path))
    digest = sha256(
        json.dumps(
            {"profile_id": profile_id, "impairments": canonical},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "profile_id": profile_id.strip(),
        "profile_sha256": digest,
        "source": str(profile_path),
        "impairments": canonical,
    }


def default_profile() -> dict[str, Any]:
    """Return the immutable nominal profile used by the published results."""
    digest = sha256(
        json.dumps(
            {
                "profile_id": DEFAULT_PROFILE_ID,
                "impairments": DEFAULT_IMPAIRMENTS,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "profile_id": DEFAULT_PROFILE_ID,
        "profile_sha256": digest,
        "source": "built-in",
        "impairments": dict(DEFAULT_IMPAIRMENTS),
    }


def to_impairment_profile(values: dict[str, Any]) -> ImpairmentProfile:
    """Convert validated profile values to the frozen impairment dataclass."""
    return ImpairmentProfile(**values, gain=1.0)


def profile_metadata(profile: dict[str, Any]) -> dict[str, Any]:
    """Metadata written to the dataset JSON and HDF5 attributes."""
    unit_profile = to_impairment_profile(profile["impairments"])
    return {
        "profile_id": profile["profile_id"],
        "profile_sha256": profile["profile_sha256"],
        "profile_source": profile["source"],
        "transmitter": asdict(unit_profile),
    }

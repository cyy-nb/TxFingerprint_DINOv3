"""Physically explicit transmitter impairments for fingerprint ablation.

Each impairment is implemented directly so it can be switched on and off
without hidden coupling or gain changes produced by a generic transform.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ImpairmentProfile:
    """Transmitter impairments expressed in directly measurable units."""

    iq_amplitude_db: float = 0.0  # ratio between the I and Q branch gains
    iq_phase_deg: float = 0.0  # quadrature error
    dc_offset_db: float = -120.0  # DC magnitude relative to signal RMS
    dc_offset_phase_rad: float = 0.0
    phase_noise_deg: float = 0.0  # per-sample phase jitter, standard deviation
    carrier_frequency_offset_hz: float = 0.0
    pa_backoff_db: float = 60.0  # output saturation relative to mean input power
    am_pm_deg: float = 0.0  # phase shift at saturation
    gain: float = 1.0


def apply_impairments(
    iq: np.ndarray,
    profile: ImpairmentProfile,
    rng: np.random.Generator | None = None,
    sample_rate: float = 1_000_000.0,
    enabled: dict[str, bool] | None = None,
) -> np.ndarray:
    """Apply each impairment in a fixed order, honouring a per-feature switch.

    ``enabled`` maps feature names to booleans. Missing names are treated as
    enabled. Names are ``iq_amplitude``, ``iq_phase``, ``dc_offset``,
    ``phase_noise``, ``cfo`` and ``nonlinear_amplifier``.
    """
    rng = rng or np.random.default_rng()
    on = {name: True for name in (
        "iq_amplitude",
        "iq_phase",
        "dc_offset",
        "phase_noise",
        "cfo",
        "nonlinear_amplifier",
    )}
    on.update(enabled or {})

    data = np.asarray(iq, dtype=np.complex128).reshape(-1)

    # I/Q imbalance as K1*x + K2*conj(x): the standard image-leakage model.
    if on["iq_amplitude"] or on["iq_phase"]:
        amplitude_ratio = 10.0 ** (profile.iq_amplitude_db / 20.0) if on["iq_amplitude"] else 1.0
        phase_error = np.deg2rad(profile.iq_phase_deg) if on["iq_phase"] else 0.0
        k1 = 0.5 * (1.0 + amplitude_ratio * np.exp(-1j * phase_error))
        k2 = 0.5 * (1.0 - amplitude_ratio * np.exp(1j * phase_error))
        data = k1 * data + k2 * np.conj(data)

    # DC offset defined against the signal's own RMS, so the dB value is
    # directly comparable to the usual "DC relative to signal" convention.
    if on["dc_offset"]:
        rms = float(np.sqrt(np.mean(np.abs(data) ** 2)))
        magnitude = rms * 10.0 ** (profile.dc_offset_db / 20.0)
        data = data + magnitude * np.exp(1j * profile.dc_offset_phase_rad)

    if on["phase_noise"] and profile.phase_noise_deg:
        jitter = rng.normal(0.0, np.deg2rad(profile.phase_noise_deg), data.size)
        data = data * np.exp(1j * jitter)

    if on["cfo"] and profile.carrier_frequency_offset_hz:
        n = np.arange(data.size, dtype=np.float64)
        data = data * np.exp(2j * np.pi * profile.carrier_frequency_offset_hz * n / sample_rate)

    if on["nonlinear_amplifier"] and profile.pa_backoff_db < 60.0:
        data = _memoryless_amplifier(data, profile)

    return np.asarray(profile.gain * data, dtype=np.complex64)


def _memoryless_amplifier(data: np.ndarray, profile: ImpairmentProfile) -> np.ndarray:
    """AM/AM tanh compression plus AM/PM, without renormalizing output power.

    Renormalizing would erase precisely the gain and compression differences a
    fingerprint experiment is meant to measure.
    """
    magnitude = np.abs(data)
    mean_power = float(np.mean(magnitude**2))
    if mean_power <= 0.0:
        return data

    saturation = mean_power * 10.0 ** (profile.pa_backoff_db / 10.0)
    output_power = saturation * np.tanh(magnitude**2 / saturation)
    output_magnitude = np.sqrt(output_power)

    phase_shift = np.zeros_like(magnitude)
    if profile.am_pm_deg:
        # Phase rotates progressively as the input approaches saturation.
        phase_shift = np.deg2rad(profile.am_pm_deg) * np.tanh(magnitude**2 / saturation)

    return output_magnitude * np.exp(1j * (np.angle(data) + phase_shift))

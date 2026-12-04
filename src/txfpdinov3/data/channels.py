"""Block-fading channel models for CFO studies.

Three channel types, all static within one capture (block fading):

  awgn      y = sqrt(P/h_loss) * x + n
  rayleigh  y = h(t) * x + n,  h a sum of complex Gaussian taps
  rician    y = (LOS + NLOS) * x + n, LOS/NLOS power split by K

Delay spread is specified in microseconds because that is what decides whether
the channel is frequency-selective for a given signal bandwidth. For a signal
of bandwidth B and an RMS delay spread tau_rms, the channel is selective when
1/(5*tau_rms) < B, i.e. tau_rms > 1/(5B). With B = 100 kHz that threshold is
2 us, so 5 us is comfortably selective and 0.2 us is flat.

All channels are normalised to unit average gain, so the requested SNR is the
SNR at the receiver and deep fades do not silently inflate it. Pass
``report_gain=True`` to get the realised |h|^2 for that particular draw.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 1_000_000.0


def _exponential_taps(
    tau_rms_us: float,
    sample_rate: float,
    rng: np.random.Generator,
    max_taps: int = 64,
) -> np.ndarray:
    """Complex Gaussian taps on a 1-sample grid with exponential power decay."""
    tau_rms_samples = max(tau_rms_us * 1e-6 * sample_rate, 0.5)
    count = int(min(max_taps, np.ceil(6.0 * tau_rms_samples) + 1))
    delays = np.arange(count, dtype=np.float64)
    power = np.exp(-delays / tau_rms_samples)
    taps = (rng.standard_normal(count) + 1j * rng.standard_normal(count)) / np.sqrt(2.0)
    taps = taps * np.sqrt(power)
    return taps / np.sqrt(np.sum(np.abs(taps) ** 2))


def _convolve_block(iq: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Full convolution truncated back to the input length (no tail wrap)."""
    return np.convolve(iq, taps, mode="full")[: iq.size]


def _noise(snr_db: float, size: int, rng: np.random.Generator) -> np.ndarray:
    sigma = np.sqrt(1.0 / (10.0 ** (snr_db / 10.0)) / 2.0)
    return sigma * (rng.standard_normal(size) + 1j * rng.standard_normal(size))


def apply_awgn(iq: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Additive white Gaussian noise at the given SNR (unit-gain input)."""
    data = np.asarray(iq, dtype=np.complex128).reshape(-1)
    power = float(np.mean(np.abs(data) ** 2))
    scaled = data / np.sqrt(power) if power > 0 else data
    return (scaled + _noise(snr_db, data.size, rng)).astype(np.complex64)


def apply_rayleigh(
    iq: np.ndarray,
    snr_db: float,
    tau_rms_us: float,
    rng: np.random.Generator,
    report_gain: bool = False,
    taps: np.ndarray | None = None,
):
    """Block Rayleigh fading with exponential power delay profile."""
    data = np.asarray(iq, dtype=np.complex128).reshape(-1)
    power = float(np.mean(np.abs(data) ** 2))
    scaled = data / np.sqrt(power) if power > 0 else data
    if taps is None:
        taps = _exponential_taps(tau_rms_us, SAMPLE_RATE, rng)
    faded = _convolve_block(scaled, taps)
    gain = float(np.mean(np.abs(faded) ** 2))
    out = faded / np.sqrt(gain) if gain > 0 else faded
    out = out + _noise(snr_db, data.size, rng)
    out = out.astype(np.complex64)
    return (out, gain) if report_gain else out


def apply_rician(
    iq: np.ndarray,
    snr_db: float,
    tau_rms_us: float,
    k_db: float,
    rng: np.random.Generator,
    report_gain: bool = False,
    taps: np.ndarray | None = None,
):
    """Block Rician fading: LOS plus Rayleigh scatter, split by K in dB."""
    data = np.asarray(iq, dtype=np.complex128).reshape(-1)
    power = float(np.mean(np.abs(data) ** 2))
    scaled = data / np.sqrt(power) if power > 0 else data

    k_lin = 10.0 ** (k_db / 10.0)
    los_amp = np.sqrt(k_lin / (k_lin + 1.0))
    nlos_amp = np.sqrt(1.0 / (k_lin + 1.0))

    phase = rng.uniform(0.0, 2.0 * np.pi)
    los = los_amp * np.exp(1j * phase)
    if taps is None:
        taps = _exponential_taps(tau_rms_us, SAMPLE_RATE, rng) * nlos_amp
        taps = np.concatenate([[los + taps[0]], taps[1:]])
    else:
        taps = np.asarray(taps, dtype=np.complex128)
    combined = _convolve_block(scaled, taps)

    gain = float(np.mean(np.abs(combined) ** 2))
    out = combined / np.sqrt(gain) if gain > 0 else combined
    out = out + _noise(snr_db, data.size, rng)
    out = out.astype(np.complex64)
    return (out, gain) if report_gain else out


def response_at(taps: np.ndarray, freq_hz: float, sample_rate: float = SAMPLE_RATE) -> complex:
    """H(f) for a tapped-delay-line channel at one frequency."""
    delays = np.arange(len(taps), dtype=np.float64)
    return complex(np.sum(taps * np.exp(-2j * np.pi * freq_hz * delays / sample_rate)))


def squaring_penalty_db(taps: np.ndarray, freq_hz: float, sample_rate: float = SAMPLE_RATE) -> float:
    """Loss seen by an x^2 tone estimator: |H(f)|^2 relative to unit gain, in dB.

    Squaring multiplies the channel response by itself, so a channel that is
    10 dB down at the carrier costs the squaring estimator 20 dB.
    """
    response = abs(response_at(taps, freq_hz, sample_rate))
    return float(20.0 * np.log10(max(response**2, 1e-12)))


def channel_frequency_response(
    kind: str,
    tau_rms_us: float,
    rng: np.random.Generator,
    k_db: float = 6.0,
    n_fft: int = 4096,
) -> np.ndarray:
    """Frequency response of one channel draw, for checking selectivity."""
    if kind == "awgn":
        return np.ones(n_fft, dtype=np.complex128)
    taps = _exponential_taps(tau_rms_us, SAMPLE_RATE, rng)
    if kind == "rician":
        k_lin = 10.0 ** (k_db / 10.0)
        los_amp = np.sqrt(k_lin / (k_lin + 1.0))
        nlos_amp = np.sqrt(1.0 / (k_lin + 1.0))
        # Direct path at delay 0 plus the scattered taps.
        taps = np.concatenate([[los_amp + nlos_amp * taps[0]], nlos_amp * taps[1:]])
    response = np.fft.fft(taps, n_fft)
    return response / np.sqrt(np.mean(np.abs(response) ** 2))


def coherence_bandwidth_hz(
    taps: np.ndarray, sample_rate: float = SAMPLE_RATE, threshold: float = 0.5
) -> float:
    """50%-coherence bandwidth from the frequency correlation of the taps.

    R(df) = sum_l |h_l|^2 exp(-j 2 pi df l / fs), normalised by R(0).
    Returns the first df where |R| falls to ``threshold``.
    """
    weights = np.abs(taps) ** 2
    weights = weights / weights.sum()
    lags = np.arange(taps.size)
    freqs = np.linspace(0.0, sample_rate / 2.0, 40001)
    corr = np.abs(np.exp(-2j * np.pi * np.outer(freqs, lags) / sample_rate) @ weights)
    below = np.nonzero(corr <= threshold)[0]
    return float(freqs[below[0]]) if below.size else float("nan")


def inband_ripple_db(
    taps: np.ndarray, bandwidth_hz: float, sample_rate: float = SAMPLE_RATE
) -> float:
    """Peak-to-null variation of |H(f)| over +/- bandwidth/2, in dB."""
    n_fft = 8192
    response = np.abs(np.fft.fft(taps, n_fft))
    freqs = np.fft.fftfreq(n_fft, 1.0 / sample_rate)
    inside = response[np.abs(freqs) <= bandwidth_hz / 2.0]
    if inside.size == 0 or inside.min() <= 0:
        return float("inf")
    return float(20.0 * np.log10(inside.max() / inside.min()))

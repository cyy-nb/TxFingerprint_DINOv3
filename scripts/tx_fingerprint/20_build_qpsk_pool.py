"""Build a deterministic QPSK source pool.

The 600-scene dataset shipped with only 600 unique base waveforms. Drawing
3000 scenes from that pool would repeat every waveform five times, so a model
could memorise waveform-specific structure instead of transmitter impairment
structure. By default this script keeps the original 600 waveforms and extends
them with TorchSig's own SRRC modulator, using deterministic seeds.

Custom experiments can use ``--fresh`` to generate every waveform from the
requested seed instead of carrying over the committed 600-waveform pool.

TorchSig 2.2 cannot be imported as a package in this environment: its top-level
import stalls. Its DSP and constellation-map modules do not import the package
top level, so they are loaded directly by file path here. The modulation recipe
is the same one used by ``constellation_modulator`` at its final rate: unit-power
QPSK symbols, ten samples per symbol at 1 MHz, SRRC rolloff 0.35, filter
transients removed, then symmetric padding to 4096 samples. The generated pool
is checked for duplicates, unit power, occupied bandwidth, and QPSK geometry.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_RATE = 1_000_000.0
SYMBOL_RATE = 100_000.0
ALPHA = 0.35


def load_torchsig_module(name: str, relative_path: str):
    """Load a TorchSig submodule from whichever environment is active.

    TorchSig 2.2 stalls on a top-level import here, so the file is loaded by
    path. Locating the package through ``importlib.find_spec`` keeps the script
    portable across Conda, venv, and container installations.
    """
    spec_location = importlib.util.find_spec("torchsig")
    if spec_location is None or not spec_location.submodule_search_locations:
        raise SystemExit(
            "torchsig is not installed in the active Python environment; "
            "activate the project environment or install the project dependencies"
        )
    path = Path(list(spec_location.submodule_search_locations)[0]) / relative_path
    if not path.exists():
        raise SystemExit(f"TorchSig source missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def check_pool(iq: np.ndarray, expected_power: float = 1.0) -> dict:
    power = np.mean(np.abs(iq) ** 2, axis=1)
    rounded = np.ascontiguousarray(np.round(iq.real, 6)).view(
        np.dtype((np.void, iq.real.dtype.itemsize * iq.shape[1]))
    )
    imag_rounded = np.ascontiguousarray(np.round(iq.imag, 6)).view(
        np.dtype((np.void, iq.imag.dtype.itemsize * iq.shape[1]))
    )
    real_unique = len(np.unique(rounded))
    imag_unique = len(np.unique(imag_rounded))

    spectrum = np.abs(np.fft.fftshift(np.fft.fft(iq, axis=1), axes=1)) ** 2
    freqs = np.fft.fftshift(np.fft.fftfreq(iq.shape[1], 1.0 / SAMPLE_RATE))
    occupied = []
    for row in spectrum:
        cumulative = np.cumsum(row)
        cumulative /= cumulative[-1]
        low = freqs[np.searchsorted(cumulative, 0.005)]
        high = freqs[np.searchsorted(cumulative, 0.995)]
        occupied.append(high - low)

    symbol_errors = []
    for row in iq[: min(200, len(iq))]:
        # Symbol timing is not assumed: search the ten integer sample phases
        # and keep the cleanest QPSK-geometry phase for each waveform.
        best = float("inf")
        for offset in range(10):
            symbols = row[1000 + offset : 3500 : 10]
            symbols = symbols / np.sqrt(np.mean(np.abs(symbols) ** 2))
            error = np.mean(
                np.abs(np.abs(symbols.real) - 1.0 / np.sqrt(2.0))
                + np.abs(np.abs(symbols.imag) - 1.0 / np.sqrt(2.0))
            )
            best = min(best, float(error))
        symbol_errors.append(best)

    summary = {
        "count": int(len(iq)),
        "unique_real": int(real_unique),
        "unique_imag": int(imag_unique),
        "unique_joint_by_rounded_halves": bool(
            real_unique == len(iq) and imag_unique == len(iq)
        ),
        "power_mean": float(power.mean()),
        "power_max_abs_error": float(np.max(np.abs(power - expected_power))),
        "occupied_99pct_mhz": {
            "mean": float(np.mean(occupied) / 1e6),
            "p05": float(np.percentile(occupied, 5) / 1e6),
            "median": float(np.median(occupied) / 1e6),
            "p95": float(np.percentile(occupied, 95) / 1e6),
        },
        "qpsk_symbol_geometry_mae": float(np.mean(symbol_errors)),
    }
    return summary


def waveform_digest(iq: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(iq).tobytes(order="C")).hexdigest()


def fresh_seed_namespace(seed: int) -> int:
    """Derive a reproducible stream that cannot collide with pool extension."""
    digest = sha256(f"rf-signal-synthesis/fresh/{seed}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base",
        default="datasets/tx_fingerprint/source_qpsk_iq_len4096.h5",
        help=(
            "existing source pool whose waveforms are retained unchanged; "
            "ignored with --fresh"
        ),
    )
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="generate all ``--count`` waveforms from --seed without a base pool",
    )
    parser.add_argument(
        "--out",
        default="datasets/tx_fingerprint/source_qpsk_iq_len4096_3000.h5",
    )
    args = parser.parse_args()

    base_path = None if args.fresh else _ROOT / args.base
    if base_path is None:
        base = np.empty((0, args.length), dtype=np.complex64)
    else:
        with h5py.File(base_path, "r") as handle:
            base = np.asarray(handle["iq"][:, : args.length], dtype=np.complex64)
    base = base / np.sqrt(
        np.mean(np.abs(base) ** 2, axis=1, keepdims=True)
    ) if len(base) else base

    needed = args.count - len(base)
    if needed < 0:
        raise SystemExit(
            f"base pool already has {len(base)} waveforms, more than {args.count}; "
            "pass --fresh to generate an independent pool"
        )

    dsp = load_torchsig_module(
        "torchsig_dsp_for_qpsk", "utils/dsp.py"
    )
    maps = load_torchsig_module(
        "torchsig_constellation_maps_for_qpsk",
        "signals/builders/constellation_maps.py",
    )
    # A symbol rate of 100 kHz at 1 MHz is ten samples per symbol. Generating
    # it directly avoids fractional resampling phase drift between segments.
    import scipy.signal as sp

    symbol_map = maps.all_symbol_maps["qpsk"]
    symbol_map = symbol_map / np.sqrt(np.mean(np.abs(symbol_map) ** 2))
    samples_per_symbol = int(round(SAMPLE_RATE / SYMBOL_RATE))
    span = 4
    pulse = dsp.srrc_taps(samples_per_symbol, span, ALPHA)

    def modulate(rng: np.random.Generator) -> np.ndarray:
        # Match the TorchSig baseband builder: remove the filter transients and
        # then pad symmetrically to the requested capture length.
        n_symbols = max(int(np.floor(args.length / samples_per_symbol)) - 2 * span, 1)
        symbols = symbol_map[rng.integers(0, len(symbol_map), size=n_symbols)]
        output = sp.upfirdn(pulse, symbols, up=samples_per_symbol, down=1)
        output = output.astype(np.complex64)
        if len(output) < args.length:
            output = dsp.pad_head_tail_to_length(output, args.length)
        else:
            output = dsp.slice_tail_to_length(output, args.length)
        return np.asarray(output, dtype=np.complex64)

    generated = np.empty((needed, args.length), dtype=np.complex64)
    stream_seed = fresh_seed_namespace(args.seed) if args.fresh else args.seed
    for index in range(needed):
        rng = np.random.default_rng(stream_seed + 1_000_003 * index)
        waveform = modulate(rng)
        waveform = waveform / np.sqrt(np.mean(np.abs(waveform) ** 2))
        generated[index] = waveform.astype(np.complex64)
        if (index + 1) % 100 == 0 or index + 1 == needed:
            print(f"generated {index + 1}/{needed}", flush=True)

    pool = np.concatenate([base.astype(np.complex64), generated], axis=0)
    summary = check_pool(pool)
    if not summary["unique_joint_by_rounded_halves"]:
        raise RuntimeError(f"duplicate waveforms detected: {summary}")
    if summary["power_max_abs_error"] > 1e-5:
        raise RuntimeError(f"power normalisation failed: {summary}")
    if summary["qpsk_symbol_geometry_mae"] > 0.22:
        raise RuntimeError(f"generated waveforms are not QPSK-like: {summary}")

    out = _ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as handle:
        handle.create_dataset(
            "iq", data=pool, compression="gzip", compression_opts=4
        )
        handle.attrs["iq_length"] = args.length
        handle.attrs["modulation"] = "qpsk"
        handle.attrs["sample_rate_hz"] = SAMPLE_RATE
        handle.attrs["symbol_rate_hz"] = SYMBOL_RATE
        handle.attrs["pulse_shape"] = "srrc"
        handle.attrs["alpha_rolloff"] = ALPHA
        handle.attrs["num_samples"] = len(pool)
        handle.attrs["generation_mode"] = (
            "fresh" if args.fresh else "extend"
        )
        handle.attrs["source_pool"] = (
            str(base_path.relative_to(_ROOT)) if base_path is not None else ""
        )
        handle.attrs["retained_original"] = len(base)
        handle.attrs["generated_new"] = needed
        handle.attrs["rng_seed"] = args.seed
        handle.attrs["waveform_stream_seed"] = stream_seed
        handle.attrs["generator"] = (
            "torchsig.utils.dsp + constellation_maps (constellation_modulator recipe)"
        )

    metadata = {
        "source": (
            str(base_path.relative_to(_ROOT)) if base_path is not None else None
        ),
        "generation_mode": "fresh" if args.fresh else "extend",
        "output": str(out.relative_to(_ROOT)),
        "waveform_sha256": waveform_digest(pool),
        "retained_original": int(len(base)),
        "generated_new": int(needed),
        "modulation": "qpsk",
        "pulse_shape": "srrc",
        "alpha_rolloff": ALPHA,
        "sample_rate_hz": SAMPLE_RATE,
        "symbol_rate_hz": SYMBOL_RATE,
        "rng_seed": args.seed,
        "waveform_stream_seed": stream_seed,
        "seed_rule": (
            "numpy.default_rng(fresh_seed_namespace(seed) + 1000003 * index)"
            if args.fresh
            else "numpy.default_rng(seed + 1000003 * index)"
        ),
        "checks": summary,
    }
    out.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

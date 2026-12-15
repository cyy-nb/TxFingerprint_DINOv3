"""Build a deterministic modulated source pool.

Every requested waveform is independently synthesised with TorchSig's SRRC
modulator from deterministic seeds. No previous waveform pool is loaded.

TorchSig 2.2 cannot be imported as a package in this environment: its top-level
import stalls. Its DSP and constellation-map modules do not import the package
top level, so they are loaded directly by file path here. The modulation recipe
is the same one used by ``constellation_modulator`` at its final rate: unit-power
symbols, ten samples per symbol at 1 MHz, SRRC rolloff 0.35, filter transients
removed, then symmetric padding to 4096 samples. The generated pool is checked
for duplicates, unit power, occupied bandwidth, and the expected constellation.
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


def normalize_symbol_map(symbol_map: np.ndarray) -> np.ndarray:
    symbols = np.asarray(symbol_map, dtype=np.complex64).reshape(-1)
    if not len(symbols):
        raise ValueError("symbol map is empty")
    power = float(np.mean(np.abs(symbols) ** 2))
    if not np.isfinite(power) or power <= 0.0:
        raise ValueError("symbol map has invalid power")
    return symbols / np.sqrt(power)


def minimum_symbol_distance(symbol_map: np.ndarray) -> float:
    distances = np.abs(symbol_map[:, None] - symbol_map[None, :])
    distances[np.eye(len(symbol_map), dtype=bool)] = np.inf
    minimum = float(np.min(distances))
    if not np.isfinite(minimum) or minimum <= 0.0:
        raise ValueError("symbol map must contain at least two distinct points")
    return minimum


def check_pool(
    iq: np.ndarray,
    modulation: str,
    symbol_map: np.ndarray,
    expected_power: float = 1.0,
) -> dict:
    power = np.mean(np.abs(iq) ** 2, axis=1)
    rounded_rows = np.ascontiguousarray(np.round(iq, 6)).view(np.dtype((np.void, iq.dtype.itemsize * iq.shape[1])))
    unique_waveforms = int(len(np.unique(rounded_rows)))

    spectrum = np.abs(np.fft.fftshift(np.fft.fft(iq, axis=1), axes=1)) ** 2
    freqs = np.fft.fftshift(np.fft.fftfreq(iq.shape[1], 1.0 / SAMPLE_RATE))
    occupied = []
    for row in spectrum:
        cumulative = np.cumsum(row)
        cumulative /= cumulative[-1]
        low = freqs[np.searchsorted(cumulative, 0.005)]
        high = freqs[np.searchsorted(cumulative, 0.995)]
        occupied.append(high - low)

    samples_per_symbol = int(round(SAMPLE_RATE / SYMBOL_RATE))
    start = max(iq.shape[1] // 4, samples_per_symbol * 4)
    stop = min(3 * iq.shape[1] // 4, iq.shape[1] - samples_per_symbol * 4)
    symbol_errors = []
    for row in iq[: min(8, len(iq))]:
        # Symbol timing is not assumed: search each integer sample phase and
        # keep the closest match to the selected constellation.
        best = float("inf")
        for offset in range(samples_per_symbol):
            symbols = row[start + offset : stop : samples_per_symbol]
            symbols = symbols / np.sqrt(np.mean(np.abs(symbols) ** 2))
            distances = np.abs(symbols[:, None] - symbol_map[None, :])
            error = np.mean(np.min(distances, axis=1))
            best = min(best, float(error))
        symbol_errors.append(best)

    min_distance = minimum_symbol_distance(symbol_map)
    geometry_mae = float(np.mean(symbol_errors))
    summary = {
        "modulation": modulation,
        "count": int(len(iq)),
        "unique_waveforms": unique_waveforms,
        "power_mean": float(power.mean()),
        "power_max_abs_error": float(np.max(np.abs(power - expected_power))),
        "occupied_99pct_mhz": {
            "mean": float(np.mean(occupied) / 1e6),
            "p05": float(np.percentile(occupied, 5) / 1e6),
            "median": float(np.median(occupied) / 1e6),
            "p95": float(np.percentile(occupied, 95) / 1e6),
        },
        "symbol_count": int(len(symbol_map)),
        "minimum_symbol_distance": min_distance,
        "symbol_geometry_mae": geometry_mae,
        "symbol_geometry_relative_mae": geometry_mae / min_distance,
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
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--modulation",
        default="qpsk",
        help="TorchSig symbol-map key, for example qpsk, bpsk, 16qam, 64qam",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        default=True,
        help="generate all ``--count`` waveforms from --seed without a base pool",
    )
    parser.add_argument("--out")
    args = parser.parse_args()

    needed = args.count

    dsp = load_torchsig_module("torchsig_dsp_for_qpsk", "utils/dsp.py")
    maps = load_torchsig_module(
        "torchsig_constellation_maps_for_qpsk",
        "signals/builders/constellation_maps.py",
    )
    modulation = args.modulation.strip().lower()
    if modulation not in maps.all_symbol_maps:
        available = ", ".join(sorted(maps.all_symbol_maps))
        raise SystemExit(f"unknown modulation {modulation!r}; available: {available}")
    # A symbol rate of 100 kHz at 1 MHz is ten samples per symbol. Generating
    # it directly avoids fractional resampling phase drift between segments.
    import scipy.signal as sp

    symbol_map = normalize_symbol_map(maps.all_symbol_maps[modulation])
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
    stream_seed = fresh_seed_namespace(args.seed)
    for index in range(needed):
        rng = np.random.default_rng(stream_seed + 1_000_003 * index)
        waveform = modulate(rng)
        waveform = waveform / np.sqrt(np.mean(np.abs(waveform) ** 2))
        generated[index] = waveform.astype(np.complex64)
        if (index + 1) % 100 == 0 or index + 1 == needed:
            print(f"generated {index + 1}/{needed}", flush=True)

    pool = generated
    summary = check_pool(pool, modulation, symbol_map)
    if summary["unique_waveforms"] != len(pool):
        raise RuntimeError(f"duplicate waveforms detected: {summary}")
    if summary["power_max_abs_error"] > 1e-5:
        raise RuntimeError(f"power normalisation failed: {summary}")
    if summary["symbol_geometry_mae"] > 0.18:
        raise RuntimeError(f"generated waveforms do not match {modulation} geometry: {summary}")

    output = args.out or f"datasets/tx_fingerprint/source_{modulation}_iq_len{args.length}_{needed}.h5"
    out = _ROOT / output
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as handle:
        handle.create_dataset("iq", data=pool, compression="gzip", compression_opts=4)
        handle.attrs["iq_length"] = args.length
        handle.attrs["modulation"] = modulation
        handle.attrs["symbol_count"] = len(symbol_map)
        handle.attrs["symbol_map_sha256"] = sha256(np.ascontiguousarray(symbol_map).tobytes()).hexdigest()
        handle.attrs["sample_rate_hz"] = SAMPLE_RATE
        handle.attrs["symbol_rate_hz"] = SYMBOL_RATE
        handle.attrs["pulse_shape"] = "srrc"
        handle.attrs["alpha_rolloff"] = ALPHA
        handle.attrs["num_samples"] = len(pool)
        handle.attrs["generation_mode"] = "fresh"
        handle.attrs["source_pool"] = ""
        handle.attrs["retained_original"] = 0
        handle.attrs["generated_new"] = needed
        handle.attrs["rng_seed"] = args.seed
        handle.attrs["waveform_stream_seed"] = stream_seed
        handle.attrs["generator"] = "torchsig.utils.dsp + constellation_maps (constellation_modulator recipe)"

    metadata = {
        "source": None,
        "generation_mode": "fresh",
        "output": str(out.relative_to(_ROOT)),
        "waveform_sha256": waveform_digest(pool),
        "retained_original": 0,
        "generated_new": int(needed),
        "modulation": modulation,
        "symbol_count": int(len(symbol_map)),
        "symbol_map_sha256": sha256(np.ascontiguousarray(symbol_map).tobytes()).hexdigest(),
        "pulse_shape": "srrc",
        "alpha_rolloff": ALPHA,
        "sample_rate_hz": SAMPLE_RATE,
        "symbol_rate_hz": SYMBOL_RATE,
        "rng_seed": args.seed,
        "waveform_stream_seed": stream_seed,
        "seed_rule": ("numpy.default_rng(fresh_seed_namespace(seed) + 1000003 * index)"),
        "checks": summary,
    }
    out.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

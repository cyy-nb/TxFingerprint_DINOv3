"""Generate transmitter fingerprint data across channel conditions.

Stage A asks a physical question: can each transmitter impairment still be
observed after a channel? It deliberately contains no receiver model.

Every scene uses one base waveform, one transmitter phase-noise realisation,
one noise realisation and one set of 20-tap Rayleigh coefficients. All channel
conditions are then generated from that same scene, so AWGN, Rayleigh, and
Rician with different K values differ only in their channel structure.

The nominal (fingerprint-free) channel output is normalised to unit power and
the same scale is applied to every fingerprint variant in that scene/channel.
This fixes the SNR at 10 dB without removing relative fingerprint gain changes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from txfpdinov3.channel_conditions import (
    DEFAULT_K_DBS, REFERENCE_CONDITIONS, condition_k_dbs, condition_names,
    parse_conditions, parse_k_dbs, rician_k_db,
)
from txfpdinov3.data import channels, impairments
from txfpdinov3.data.transmitter_profiles import (
    default_profile,
    load_profile,
    profile_metadata,
    to_impairment_profile,
)

SAMPLE_RATE = 1_000_000.0
FEATURES = (
    "iq_amplitude",
    "iq_phase",
    "dc_offset",
    "cfo",
    "phase_noise",
    "nonlinear_amplifier",
)


def build_detection_masks() -> list[tuple[str, dict[str, bool]]]:
    """Only the seven variants needed by paired presence detection."""
    out = [("all_on", {f: True for f in FEATURES})]
    for feature in FEATURES:
        out.append((f"without_{feature}", {f: f != feature for f in FEATURES}))
    return out


def transmitter_profile(profile_path: str | None = None) -> dict:
    """Load the nominal profile or a researcher-supplied impairment profile."""
    if profile_path is None:
        return default_profile()
    return load_profile(profile_path)


def condition_specs(names: tuple[str, ...]) -> list[dict]:
    return [
        {"name": name, "channel": name, "k_db": float("nan")} if name in REFERENCE_CONDITIONS
        else {"name": name, "channel": "rician", "k_db": rician_k_db(name)}
        for name in names
    ]


def channel_taps(spec: dict, rayleigh_taps: np.ndarray, los_phase: float) -> np.ndarray | None:
    if spec["channel"] == "awgn":
        return None
    if spec["channel"] == "rayleigh":
        return rayleigh_taps

    k_lin = 10.0 ** (spec["k_db"] / 10.0)
    los_amplitude = np.sqrt(k_lin / (k_lin + 1.0))
    nlos_amplitude = np.sqrt(1.0 / (k_lin + 1.0))
    return np.concatenate(
        [
            [los_amplitude * np.exp(1j * los_phase) + nlos_amplitude * rayleigh_taps[0]],
            nlos_amplitude * rayleigh_taps[1:],
        ]
    )


def apply_taps(iq: np.ndarray, taps: np.ndarray | None) -> np.ndarray:
    if taps is None:
        return np.asarray(iq, dtype=np.complex128)
    return channels._convolve_block(np.asarray(iq, dtype=np.complex128), taps)


def split_sizes(total: int) -> tuple[int, int, int]:
    n_train = int(round(total * 0.70))
    n_val = int(round(total * 0.15))
    return n_train, n_val, total - n_train - n_val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clean",
        default="datasets/tx_fingerprint/source_qpsk_iq_len4096.h5",
        help="clean modulated source pool; its modulation is recorded in the dataset",
    )
    parser.add_argument(
        "--modulation",
        help="optional expected modulation; rejects a source pool generated with another modulation",
    )
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--scenes", type=int, default=120)
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--tau-rms-us", type=float, default=5.0)
    parser.add_argument("--taps", type=int, default=20)
    channel_args = parser.add_mutually_exclusive_group()
    channel_args.add_argument("--k-dbs", default="0,6,12")
    channel_args.add_argument("--dataset-conditions", help="exact comma-separated channel conditions")
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument(
        "--profile",
        help=("versioned transmitter impairment JSON; defaults to the built-in qpsk_nominal_v1 profile"),
    )
    parser.add_argument(
        "--source-pool-sha256",
        help="optional SHA-256 of the source waveform matrix, recorded for provenance",
    )
    parser.add_argument("--out", default="datasets/tx_fingerprint/formal_2048_600scene.h5")
    args = parser.parse_args()
    try:
        names = (parse_conditions(args.dataset_conditions) if args.dataset_conditions is not None
                 else condition_names(parse_k_dbs(args.k_dbs)))
    except ValueError as error:
        parser.error(str(error))

    clean_path = Path(args.clean)
    if not clean_path.exists():
        raise SystemExit(f"clean source pool missing: {clean_path}")

    with h5py.File(clean_path, "r") as handle:
        clean = np.asarray(handle["iq"], dtype=np.complex64)
        pool_modulation = str(handle.attrs.get("modulation", "qpsk")).lower()
        if args.modulation is not None and args.modulation.lower() != pool_modulation:
            raise SystemExit(
                f"source pool modulation is {pool_modulation!r}, but --modulation requested {args.modulation!r}"
            )
    if clean.shape[1] < args.length:
        raise SystemExit(f"clean pool has {clean.shape[1]} samples, requested {args.length}")
    clean = clean[:, : args.length]
    clean = clean / np.sqrt(np.mean(np.abs(clean) ** 2, axis=1, keepdims=True))
    clean = clean.astype(np.complex64)
    if args.scenes > len(clean):
        raise SystemExit(f"requested {args.scenes} scenes but only {len(clean)} base waveforms exist")

    # Split by base waveform before drawing scenes. A base appears exactly once
    # in the whole file, so no waveform is shared across train/val/test.
    order = np.random.default_rng(args.seed).permutation(len(clean))
    selected_bases = order[: args.scenes]
    n_train, n_val, n_test = split_sizes(args.scenes)
    splits = np.concatenate(
        [
            np.zeros(n_train, dtype=np.int8),
            np.ones(n_val, dtype=np.int8),
            np.full(n_test, 2, dtype=np.int8),
        ]
    )

    k_values = condition_k_dbs(names)
    specs = condition_specs(names)
    masks = build_detection_masks()
    n_scenes = args.scenes
    n_conditions = len(specs)
    n_variants = len(masks)
    total = n_scenes * n_conditions * n_variants

    iq_out = np.empty((total, args.length), dtype=np.complex64)
    scene_out = np.empty(total, dtype=np.int32)
    condition_width = max(24, max(len(spec["name"]) for spec in specs))
    condition_out = np.empty(total, dtype=f"S{condition_width}")
    channel_out = np.empty(total, dtype="S8")
    k_out = np.empty(total, dtype=np.float32 if k_values == DEFAULT_K_DBS else np.float64)
    split_out = np.empty(total, dtype=np.int8)
    base_out = np.empty(total, dtype=np.int32)
    variant_out = np.empty(total, dtype="S32")
    mask_out = np.empty(total, dtype="S6")
    active_out = np.zeros((total, len(FEATURES)), dtype=np.int8)
    common_gain_out = np.empty(total, dtype=np.float32)
    taps_out = np.zeros((n_scenes, args.taps), dtype=np.complex64)
    los_phase_out = np.empty(n_scenes, dtype=np.float32)

    profile = transmitter_profile(args.profile)
    tx = to_impairment_profile(profile["impairments"])
    cursor = 0
    print(f"{n_scenes} scenes x {n_conditions} conditions x {n_variants} variants = {total} captures")
    print(f"conditions={[s['name'] for s in specs]}")
    print(f"snr={args.snr_db:g} dB tau_rms={args.tau_rms_us:g} us taps={args.taps} length={args.length}")

    for scene in range(n_scenes):
        base_id = int(selected_bases[scene])
        waveform = clean[base_id]
        scene_rng = np.random.default_rng(args.seed + 100_000 + scene)

        # Shared by every condition and every fingerprint mask in this scene.
        rayleigh_taps = channels._exponential_taps(args.tau_rms_us, SAMPLE_RATE, scene_rng, max_taps=args.taps)
        if len(rayleigh_taps) != args.taps:
            raise RuntimeError(f"channel generated {len(rayleigh_taps)} taps, expected {args.taps}")
        los_phase = float(scene_rng.uniform(0.0, 2.0 * np.pi))
        noise = scene_rng.standard_normal(args.length) + 1j * scene_rng.standard_normal(args.length)
        tx_rng_seed = int(scene_rng.integers(0, 2**31 - 1))
        taps_out[scene] = rayleigh_taps
        los_phase_out[scene] = los_phase

        nominal_mask = {feature: False for feature in FEATURES}
        nominal_tx = impairments.apply_impairments(
            waveform,
            tx,
            rng=np.random.default_rng(tx_rng_seed),
            sample_rate=SAMPLE_RATE,
            enabled=nominal_mask,
        )

        for spec in specs:
            taps = channel_taps(spec, rayleigh_taps, los_phase)
            nominal_faded = apply_taps(nominal_tx, taps)
            nominal_power = float(np.mean(np.abs(nominal_faded) ** 2))
            # Common gain for every variant in this scene/channel. It fixes the
            # reference SNR without renormalising each impaired waveform.
            common_scale = 1.0 / np.sqrt(max(nominal_power, 1e-20))
            common_gain_db = 20.0 * np.log10(common_scale)
            noise_scale = np.sqrt(10.0 ** (-args.snr_db / 10.0) / 2.0)

            for variant_name, enabled in masks:
                shaped = impairments.apply_impairments(
                    waveform,
                    tx,
                    rng=np.random.default_rng(tx_rng_seed),
                    sample_rate=SAMPLE_RATE,
                    enabled=enabled,
                )
                faded = apply_taps(shaped, taps) * common_scale
                final = faded + noise_scale * noise

                iq_out[cursor] = final.astype(np.complex64)
                scene_out[cursor] = scene
                condition_out[cursor] = spec["name"].encode()
                channel_out[cursor] = spec["channel"].encode()
                k_out[cursor] = spec["k_db"]
                split_out[cursor] = splits[scene]
                base_out[cursor] = base_id
                variant_out[cursor] = variant_name.encode()
                mask_out[cursor] = "".join("1" if enabled[feature] else "0" for feature in FEATURES).encode()
                active_out[cursor] = [int(enabled[feature]) for feature in FEATURES]
                common_gain_out[cursor] = common_gain_db
                cursor += 1

        if (scene + 1) % 10 == 0 or scene + 1 == n_scenes:
            print(f"  {cursor}/{total}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as handle:
        handle.create_dataset("iq", data=iq_out, compression="gzip", compression_opts=4)
        handle.create_dataset("scene_id", data=scene_out)
        handle.create_dataset("condition", data=condition_out)
        handle.create_dataset("channel", data=channel_out)
        handle.create_dataset("k_db", data=k_out)
        handle.create_dataset("split", data=split_out)
        handle.create_dataset("base_id", data=base_out)
        handle.create_dataset("variant", data=variant_out)
        handle.create_dataset("fp_mask", data=mask_out)
        handle.create_dataset("fp_active", data=active_out)
        handle.create_dataset("common_gain_db", data=common_gain_out)
        handle.create_dataset("rayleigh_taps", data=taps_out)
        handle.create_dataset("los_phase_rad", data=los_phase_out)
        handle.create_dataset("feature_names", data=np.array(FEATURES, dtype="S32"))
        for field in tx.__dataclass_fields__:
            handle.attrs[f"tx_{field}"] = float(getattr(tx, field))
        handle.attrs["sample_rate_hz"] = SAMPLE_RATE
        handle.attrs["iq_length"] = args.length
        handle.attrs["modulation"] = pool_modulation
        handle.attrs["snr_db"] = args.snr_db
        handle.attrs["tau_rms_us"] = args.tau_rms_us
        handle.attrs["num_taps"] = args.taps
        handle.attrs["k_dbs"] = k_values
        if args.dataset_conditions is not None:
            handle.attrs["dataset_conditions"] = np.array(names, dtype=f"S{condition_width}")
        handle.attrs["receiver_model"] = "none"
        handle.attrs["raw_iq_grid"] = [64, 32]
        handle.attrs["image_size"] = 448
        handle.attrs["constellation_bins"] = 128
        handle.attrs["constellation_range"] = [-1.5, 1.5]
        handle.attrs["rng_seed"] = args.seed
        handle.attrs["profile_id"] = profile["profile_id"]
        handle.attrs["profile_sha256"] = profile["profile_sha256"]
        if args.source_pool_sha256:
            handle.attrs["source_pool_sha256"] = args.source_pool_sha256

    meta = {
        "inputs": vars(args),
        "counts": {
            "captures": int(total),
            "scenes": n_scenes,
            "conditions": n_conditions,
            "variants": n_variants,
            "train": int(np.sum(split_out == 0)),
            "val": int(np.sum(split_out == 1)),
            "test": int(np.sum(split_out == 2)),
        },
        "condition_specs": specs,
        "features": list(FEATURES),
        "variants": [name for name, _ in masks],
        "transmitter_profile": profile_metadata(profile),
        "source_pool": {
            "path": str(clean_path),
            "waveforms": int(len(clean)),
            "sha256": args.source_pool_sha256,
            "modulation": pool_modulation,
        },
        "modulation": pool_modulation,
        "receiver": None,
        "channel": {
            "delay_spread_us": args.tau_rms_us,
            "num_taps": args.taps,
            "time_varying": False,
        },
        "note": (
            "Rician K=0 has equal LOS and NLOS power. The separate Rayleigh "
            "condition has no LOS; both reuse the same NLOS tap realisation, "
            "but they are distinct channel conditions."
        ),
        "representation": {
            "raw_iq_grid": [64, 32],
            "raw_iq_layout": "one measured sample per grid cell; resize to 448",
            "image_size": 448,
            "constellation_bins": 128,
            "constellation_range": [-1.5, 1.5],
            "constellation_density_scale": 4.0,
            "images_generated_at_train_time": True,
        },
        "normalization": (
            "nominal channel output is unit power; that common scale is applied "
            "to every fingerprint variant in the same scene/channel"
        ),
        "size_mb": round(out.stat().st_size / 1e6, 1),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out} ({meta['size_mb']} MB)")


if __name__ == "__main__":
    main()

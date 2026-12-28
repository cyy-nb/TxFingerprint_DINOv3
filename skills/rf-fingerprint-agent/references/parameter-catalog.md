# Parameter Catalog

Resolve values from the user's request, the relevant stage CLI, and
`skills/rf-fingerprint-contracts/contracts.json`. These defaults describe a
unified smoke plan. Pass them explicitly when a stage command defaults to a
larger run.

## Shared defaults

| Parameter | Smoke default | Formal/default protocol | Notes |
| --- | --- | --- | --- |
| preset | `smoke` | `formal` only after confirmation | Controls cost and scale |
| scenes | 20 | 3000 | Fresh waveforms per run |
| modulation | `qpsk` | `qpsk` | One modulation per dataset |
| SNR | 10 dB | 10 dB | Do not change silently |
| channels | `awgn` in the default detector smoke plan | all default channels | Synthesis includes AWGN, Rayleigh, and Rician K=0,6,12 dB by default |
| detector model | `train_new` | explicit choice | `use_formal_3000` is inference-only |
| report metrics | `auc,pd` | `auc,pd` | `pfa` is always retained in line chart |

## Signal synthesis

The user can set these values:

- `scenes`, `modulation`, `snr_db`, `length`, `tau_rms_us`, `taps`;
- `pool_seed` and `dataset_seed`;
- nominal profile versus a custom profile with the eight impairment values.

The eight custom values are `iq_amplitude_db`, `iq_phase_deg`, `dc_offset_db`,
`dc_offset_phase_rad`, `phase_noise_deg`, `carrier_frequency_offset_hz`,
`pa_backoff_db`, and `am_pm_deg`. A custom profile always requires confirmation.

Pass an explicit Rician K list in dB as `--k-dbs=-3,3.5,9`. The list
replaces the default Rician K list for that run. AWGN and Rayleigh are still
generated. Record the exact values in `execution.rician_k_dbs` and show the
custom experiment configuration for confirmation. Condition IDs are
`rician_k-3`, `rician_k3p5`, and `rician_k9` for this example.

Keep the six impairment types, seven variants, data splits, and fresh independent
generation. Match existing inputs by the actual HDF5 condition labels before
planning imaging or detection.

For each new signal request use `run.py all --fresh` with explicit run-local
`--pool` and `--dataset` paths. Use `--pool-seed` and `--dataset-seed` when the
request specifies seeds. The nominal profile is `qpsk_nominal_v1`; when the
user requests a custom profile, plan a separate profile file and show its
exact values for confirmation.

The native complete-pipeline CLI exposes fewer overrides than signal synthesis.
It accepts `--k-dbs` and `--conditions`. With a custom K list, it previews
all generated conditions and detects all unless the user supplies a subset.
Read its `--help` before promising a custom setting such as explicit seeds or
SNR in a complete run. If the native runner cannot carry a required override,
ask the user how to scope the task.

## IQ imaging

Editable values include `representation` (`constellation`, `raw_iq`, `i_only`,
`q_only`, `constellation_iq`), `condition`, `rows`, color mode, and output
directory. The fixed image contract is 448x448, fixed density range and bins,
fixed raw-IQ grid, and no per-image contrast normalization.

For HDF5, `--rows` are relative to `--condition` when supplied and are global
row numbers otherwise. `--condition all` applies the requested row offsets to
each available condition. A user-supplied complex NumPy array uses `--npy`.

## Fingerprint detection

Editable values include conditions, `model_mode`, epochs for `train_new`, batch
settings, cache directory, checkpoint directory, result path, and target PFA.
The formal checkpoint directory is read-only under `use_formal_3000`.
When using formal checkpoints, show the exact checkpoint paths and gather
confirmation even if the user named that model mode. Use a new token cache
for a new dataset.
For a custom K condition with no matching checkpoint, use `train_new`.

Fixed values include labels (`all_on` versus `without_<feature>`), two branches,
784 tokens per branch for the formal protocol, validation threshold selection,
and `model.eval()` scoring.

## Report

Editable values include result input(s), output directory, and requested heatmap
metrics. Condition order, feature order, macro-average rules, and measured PFA
semantics come from the contract and cannot be overridden.

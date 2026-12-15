# Transmitter-fingerprint dataset

The former QPSK base pool `source_qpsk_iq_len4096.h5` (600 waveforms) was removed
at the user's request. All new generation independently synthesises the requested
number of waveforms; it does not inherit or sample from an older pool. Existing
derived datasets below are historical artifacts and are excluded from Git:

| File | Size | Purpose |
| --- | ---: | --- |
| `source_qpsk_iq_len4096_3000.h5` | 75 MB | expanded 3000-waveform pool |
| `token_2048_3000scene.h5` | 1.5 GB | main 105,000-capture dataset |
| `formal_2048_600scene.h5` | 305 MB | 600-scene ablation dataset |

Generate a new independent pool and dataset using an unused output path:

```powershell
python skills/rf-signal-synthesis/scripts/run.py all --scenes 3000 --fresh --pool output/new_run/source_pool.h5 --dataset output/new_run/dataset.h5
```

Each scene pairs `all_on` with six `without_X` captures under five channel
conditions: AWGN, Rayleigh, and Rician K=0/6/12 dB. The JSON files record the
transmitter impairments, channel parameters, split counts, and image settings.
The fixed 10 dB SNR, ideal receiver, and single-transmitter scope are part of the
experimental definition, not optional defaults.

Fresh synthesis changes source-waveform provenance relative to historical
base-pool experiments. Preserve that distinction when comparing results.

New datasets also record `profile_id` and `profile_sha256`. The default
`qpsk_nominal_v1` reproduces the published transmitter; alternate profiles may
change only the eight impairment strengths listed in
`configs/transmitter_profiles/`.

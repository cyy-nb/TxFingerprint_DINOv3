# Transmitter-fingerprint dataset

The repository keeps the small QPSK base pool
`source_qpsk_iq_len4096.h5` (600 unique waveforms). The larger derived files
are reproducible and are excluded from Git:

| File | Size | Purpose |
| --- | ---: | --- |
| `source_qpsk_iq_len4096.h5` | 18.8 MB | committed base waveforms |
| `source_qpsk_iq_len4096_3000.h5` | 75 MB | expanded 3000-waveform pool |
| `token_2048_3000scene.h5` | 1.5 GB | main 105,000-capture dataset |
| `formal_2048_600scene.h5` | 305 MB | 600-scene ablation dataset |

Rebuild the main data from the committed base pool:

```powershell
python skills/rf-signal-synthesis/scripts/run.py all --scenes 3000
```

Each scene pairs `all_on` with six `without_X` captures under five channel
conditions: AWGN, Rayleigh, and Rician K=0/6/12 dB. The JSON files record the
transmitter impairments, channel parameters, split counts, and image settings.
The fixed 10 dB SNR, ideal receiver, and single-transmitter scope are part of the
experimental definition, not optional defaults.

New datasets also record `profile_id` and `profile_sha256`. The default
`qpsk_nominal_v1` reproduces the published transmitter; alternate profiles may
change only the eight impairment strengths listed in
`configs/transmitter_profiles/`.

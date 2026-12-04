# Contributing

Issues and pull requests are welcome. Please keep changes scoped to the
transmitter-fingerprint experiment and preserve the artifact contracts that
connect the four skills.

Before opening a pull request:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests -v
python scripts/common/check_environment.py
```

Do not commit raw HDF5 captures, token caches, model weights, generated output,
or third-party PDFs. If a change affects a metric or protocol, include the
regenerated result JSON and state whether the reported numbers are smoke-test
values or formal results.

Do not describe simulation results as over-the-air, cross-device, or real-world
generalization without a corresponding real capture dataset.

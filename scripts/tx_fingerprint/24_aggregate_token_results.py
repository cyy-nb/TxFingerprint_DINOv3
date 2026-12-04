"""Aggregate the five frozen token-detector result files.

This script only reads the per-condition JSON outputs produced by
``22_token_cross_attention.py``. It does not retrain, rescore, or change any
threshold. The combined report therefore preserves the original test metrics.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12")


def load_reporting_module():
    path = Path(__file__).with_name("22_token_cross_attention.py")
    spec = importlib.util.spec_from_file_location("tx_token_reporting", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> None:
    result_dir = _ROOT / "results/tx_fingerprint/token_cross_attention"
    conditions = {}
    source_protocols = []

    for condition in CONDITIONS:
        source = result_dir / f"{condition}.json"
        payload = json.loads(source.read_text(encoding="utf-8"))
        if condition not in payload["conditions"]:
            raise SystemExit(f"{source} does not contain condition {condition}")
        conditions[condition] = payload["conditions"][condition]
        protocol = dict(payload["protocol"])
        protocol.pop("conditions", None)
        source_protocols.append(protocol)

    if any(protocol != source_protocols[0] for protocol in source_protocols[1:]):
        raise SystemExit("per-condition protocols differ; refusing to aggregate")

    combined = {
        "conditions": conditions,
        "protocol": {
            **source_protocols[0],
            "conditions": list(CONDITIONS),
            "aggregation": "read existing per-condition test results without retraining",
            "source_files": [f"{condition}.json" for condition in CONDITIONS],
        },
    }

    out = result_dir / "all_channels.json"
    out.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    reporting = load_reporting_module()
    reporting.write_markdown(out.with_suffix(".md"), combined)
    reporting.plot_results(out.with_suffix(".png"), combined)

    for condition in CONDITIONS:
        entry = conditions[condition]
        print(
            f"{condition}: AUC={entry['macro_auc']:.4f} "
            f"PD={entry['macro_pd']:.4f} PFA={entry['macro_pfa']:.4f}"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

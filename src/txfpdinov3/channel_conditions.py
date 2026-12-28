"""Shared names and validation for the RF experiment's channel conditions."""

from __future__ import annotations

import math
from collections.abc import Iterable


DEFAULT_K_DBS = (0.0, 6.0, 12.0)
REFERENCE_CONDITIONS = ("awgn", "rayleigh")


def rician_condition(k_db: float) -> str:
    """Encode a K value losslessly with a filename-safe condition name."""
    try:
        ratio = 10.0 ** (k_db / 10.0)
    except OverflowError:
        ratio = math.inf
    if not math.isfinite(ratio) or ratio <= 0 or not math.isfinite(k_db):
        raise ValueError(f"invalid Rician K in dB: {k_db!r}")
    value = repr(float(k_db) if k_db else 0.0).removesuffix(".0")
    return "rician_k" + value.replace("e+", "e").replace(".", "p")


def parse_k_dbs(value: str) -> tuple[float, ...]:
    """Parse a nonempty comma-separated list of distinct, usable K values."""
    try:
        values = tuple(float(item) for item in value.split(","))
    except ValueError as error:
        raise ValueError(f"Rician K must be a comma-separated list of dB values: {value!r}") from error
    names = [rician_condition(k_db) for k_db in values]
    if len(set(names)) != len(names):
        raise ValueError("Rician K values must be distinct")
    return values


def rician_k_db(condition: str) -> float:
    prefix = "rician_k"
    if condition.startswith(prefix):
        try:
            value = float(condition[len(prefix):].replace("p", "."))
            if rician_condition(value) == condition:
                return value
        except ValueError:
            pass
    raise ValueError(f"unknown channel condition: {condition!r}")


def condition_names(k_dbs: tuple[float, ...]) -> tuple[str, ...]:
    return REFERENCE_CONDITIONS + tuple(rician_condition(k_db) for k_db in k_dbs)


DEFAULT_CONDITIONS = condition_names(DEFAULT_K_DBS)


def condition_k_dbs(names: Iterable[str]) -> tuple[float, ...]:
    return tuple(rician_k_db(name) for name in names if name not in REFERENCE_CONDITIONS)


def ordered_conditions(names: Iterable[str]) -> list[str]:
    """Use the published order for reference channels and sort Rician numerically."""
    seen = set(names)
    return [name for name in REFERENCE_CONDITIONS if name in seen] + sorted(
        seen.difference(REFERENCE_CONDITIONS), key=rician_k_db
    )


def parse_conditions(value: str) -> tuple[str, ...]:
    names = tuple(item.strip() for item in value.split(","))
    ordered_conditions(names)  # Validate the names without changing requested order.
    if len(set(names)) != len(names):
        raise ValueError("channel conditions must be distinct")
    return names

"""Binding policies (plan §3.10).

Every policy implements the same interface:

* ``on_arrival(req, view)`` -> decode instance to bind early, or ``None``
* ``on_prefill_done(req, view)`` -> decode instance (only called if unbound)

Prefill placement is shared (least estimated wait), so policies differ only
in *when* and *how* they bind the decode side.
"""
from __future__ import annotations

from .base import Policy
from .early import EarlyBinding
from .late import LateBinding
from .threshold import ThresholdBinding

POLICIES = {
    "early": EarlyBinding,
    "late": LateBinding,
    "threshold": ThresholdBinding,
}


def load_policy_file(path) -> type[Policy]:
    """Load the Policy subclass defined in a standalone .py file (used by
    the Engram harness: router.policy=engram/best/policy.py). The file must
    define exactly one Policy subclass, or one named ``NewPolicy``."""
    import importlib.util
    from pathlib import Path

    path = Path(path)
    spec = importlib.util.spec_from_file_location(f"policy_{path.stem}_{abs(hash(str(path.resolve())))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if isinstance(getattr(mod, "NewPolicy", None), type):
        return mod.NewPolicy
    found = [v for v in vars(mod).values()
             if isinstance(v, type) and issubclass(v, Policy) and v.__module__ == mod.__name__]
    if len(found) != 1:
        raise ValueError(f"{path}: define one Policy subclass (or NewPolicy), found {len(found)}")
    return found[0]


def make_policy(name: str, sim, cfg: dict) -> Policy:
    if name.endswith(".py"):
        from ..config import ROOT
        from pathlib import Path

        path = Path(name) if Path(name).is_absolute() else ROOT / name
        return load_policy_file(path)(sim, cfg)
    try:
        return POLICIES[name](sim, cfg)
    except KeyError:
        raise ValueError(f"unknown policy {name!r}; choose from {sorted(POLICIES)} or a .py file") from None

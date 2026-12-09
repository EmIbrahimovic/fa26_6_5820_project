"""Run several experiments as one batch on a shared, polite worker pool.

  python -m experiments.batch configs/final/*.yaml [-j 4] [--nice 19]
                              [--set key=value ...] [--out results/final] [--dry-run]

An experiment file looks like a sweep file (see experiments/sweep.py) plus a
title, the question it answers and optional variants::

    name: placement
    title: Rack-mixed placement
    question: Does late binding win once it has same-rack decode targets?
    base: {...}                      # overrides of configs/default.yaml
    grid:                            # cartesian product, as in a sweep
      cluster.placement: [by_server, rack_mixed]
      workload.skip: [0, 2000, 4000, 6000]   # replicate: disjoint trace windows
      seed: [1]                              # replicate: background (and synthetic requests)
      router.policy: [early, late, threshold, jit]
    variants:                        # optional: one-at-a-time changes, crossed with the grid
      - {label: baseline, set: {}}
      - {label: 8 NICs/server, set: {network.nics_per_server: 8}}

Identical configurations shared by several experiments run once. Every
finished run is appended to <out>/cache.jsonl, so an interrupted batch resumes
where it stopped. At the end each experiment gets <out>/<name>/summary.csv
(one row per run: grid values, variant, then every summary metric).

Workers run at low CPU priority (--nice) and default to half the cores.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import time
from multiprocessing import Pool

import yaml

from sim import Simulation, load_config, summarize
from sim.config import ROOT, deep_merge, parse_overrides, set_dotted


def expand(exp: dict, extra: dict) -> list[tuple[dict, dict]]:
    """(point, cfg) for every run of an experiment. ``point`` holds the grid
    values (and the variant label) that identify the run in its summary."""
    grid = exp.get("grid", {})
    keys = list(grid)
    variants = exp.get("variants") or [None]
    out = []
    for values in itertools.product(*(grid[k] for k in keys)):
        for var in variants:
            point = dict(zip(keys, values))
            over: dict = {}
            if var is not None:
                point = {"variant": var["label"], **point}
                for k, v in (var.get("set") or {}).items():
                    set_dotted(over, k, v)
            for k, v in zip(keys, values):
                set_dotted(over, k, v)
            cfg = load_config(overrides=deep_merge(deep_merge(exp.get("base", {}), over), extra))
            out.append((point, cfg))
    return out


def _norm(x):
    """1 and 1.0 configure the same run: hash them the same."""
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_norm(v) for v in x]
    if isinstance(x, float) and x.is_integer():
        return int(x)
    return x


def cfg_key(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(_norm(cfg), sort_keys=True, default=str).encode()).hexdigest()


# Knobs added to configs/default.yaml after runs were cached, and the only
# policies they affect. For any other policy the run is the same with or
# without the knob, so the cache also finds it under the key without it.
LATER_KNOBS = {("router", "deadline_margin"): ("deadline", "deadline_mem")}


def cache_keys(cfg: dict) -> list[str]:
    keys = [cfg_key(cfg)]
    old = {sec: dict(v) if isinstance(v, dict) else v for sec, v in cfg.items()}
    dropped = False
    for (sec, knob), pols in LATER_KNOBS.items():
        if cfg["router"]["policy"] not in pols and knob in old.get(sec, {}):
            del old[sec][knob]
            dropped = True
    if dropped:
        keys.append(cfg_key(old))
    return keys


def cached(cache: dict, cfg: dict):
    return next((cache[k] for k in cache_keys(cfg) if k in cache), None)


def _init_worker(niceness: int) -> None:
    try:
        os.nice(niceness)
    except OSError:
        pass


def run_one(job):
    key, cfg = job
    t0 = time.time()
    s = summarize(Simulation(cfg).run())
    s["wall_s"] = time.time() - t0
    return key, s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="+")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--nice", type=int, default=19, help="CPU niceness of the workers (default 19, lowest)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides applied to every run")
    ap.add_argument("--out", default="results/final")
    ap.add_argument("--dry-run", action="store_true", help="list run counts and exit")
    args = ap.parse_args()

    extra = parse_overrides(args.set)
    exps = []
    for path in args.experiments:
        with open(path) as fh:
            exp = yaml.safe_load(fh)
        exps.append((exp, expand(exp, extra)))

    out = ROOT / args.out
    cache_path = out / "cache.jsonl"
    cache: dict[str, dict] = {}
    if cache_path.exists():
        with open(cache_path) as fh:
            for line in fh:
                rec = json.loads(line)
                cache[rec["key"]] = rec["summary"]

    todo: dict[str, dict] = {}
    for exp, runs in exps:
        for _, cfg in runs:
            if cached(cache, cfg) is None:
                todo.setdefault(cfg_key(cfg), cfg)
    total = sum(len(r) for _, r in exps)
    unique = len({cfg_key(c) for _, r in exps for _, c in r})
    for exp, runs in exps:
        print(f"  {exp['name']:24s} {len(runs):4d} runs")
    print(f"{total} runs, {unique} unique, {unique - len(todo)} cached, {len(todo)} to run "
          f"on {args.jobs} workers at nice {args.nice}")
    if args.dry_run:
        return

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if todo:
        with Pool(args.jobs, initializer=_init_worker, initargs=(args.nice,)) as pool, \
                open(cache_path, "a") as cache_fh:
            for i, (k, s) in enumerate(pool.imap_unordered(run_one, list(todo.items())), 1):
                cache[k] = s
                cache_fh.write(json.dumps({"key": k, "summary": s}) + "\n")
                cache_fh.flush()
                el = time.time() - t0
                eta = el / i * (len(todo) - i)
                print(f"[{i}/{len(todo)}] {s['policy']:9s} second_mean={s['second_mean']:.3f} "
                      f"({s['wall_s']:.0f}s)  elapsed {el / 60:.1f} min, ~{eta / 60:.0f} min left", flush=True)

    for exp, runs in exps:
        rows = [{**point, **cached(cache, cfg)} for point, cfg in runs]
        path = out / exp["name"] / "summary.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote", path)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

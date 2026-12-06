"""Evaluation playground (Engram §3.1): run a candidate binding policy over a
fixed suite of scenarios and score it.

Every scenario runs once per ECMP hash salt (``ecmp_salts`` in the suite
file) and its metrics are averaged over salts: which spine a few huge
transfers hash onto otherwise swings a scenario's p99 by +-10%.

Score (lower is better). For every scenario s, with salt-averaged
second-token latency mean M and p99 P:

    r_s = sqrt( (M_policy / min(M_early, M_late)) * (P_policy / min(P_early, P_late)) )
    score = geometric mean of r_s over scenarios

So 1.0 means "as good as the better of early and late binding, in every
scenario, on both mean and tail"; below 1.0 beats both baselines. A policy
that leaves any request without a second token scores inf.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutTimeout
from pathlib import Path

import yaml

from sim import Simulation, load_config, summarize, write_requests_csv
from sim.config import ROOT, deep_merge

ENGRAM = ROOT / "engram"
SUITES = {"dev": ENGRAM / "scenarios.yaml", "test": ENGRAM / "scenarios_test.yaml"}
REFS = ENGRAM / "refs.json"
SCENARIO_TIMEOUT_S = 300

# Columns kept in the per-scenario results table.
COLUMNS = ["second_mean", "second_p99", "ttft_mean", "exposed_mean", "exposed_p99",
           "prefill_queue_mean", "decode_wait_mean", "mem_wait_mean", "frac_early",
           "frac_rack", "frac_cross", "rho_est_median", "rho_achieved_median",
           "prefill_util", "decode_util", "n_second_token", "n_requests"]

# Things a policy must not read: the true (non-stale) network and decode
# state, and anything about a request the router cannot know at bind time.
# The router legitimately sees: the stale ``view``, its own estimates
# (self.router.*), exact prefill state (it dispatches prefill itself), the
# timing model (self.sim.perf), static topology, and req.prompt_tokens.
FORBIDDEN = [
    (r"\bsim\.net\b", "true network state (use the view / router.path_bw)"),
    (r"\btopo\.links\b|\.l2s\b|\.s2l\b|\btopo\.up\b|\btopo\.down\b|\btopo\.nvlink\b",
     "link objects carry live utilisation; use view.used / view.nflows via router helpers"),
    (r"\.flows\b", "live flow sets"),
    (r"(?<!view)\.used\b|\.busy_time\b", "live link utilisation / instance busy time (read view.used instead)"),
    (r"\.output_tokens\b|\.mem_tokens\b", "output length is unknown to the router (memory checks go through router.decode_cost)"),
    (r"\.second_token\b|\.completion\b|\.transfer_end\b|\.prefill_end\b|\.decoded\b",
     "future request timestamps"),
    (r"\bengine\.(?!now\b)", "event queue internals (engine.now is fine)"),
    (r"\bdecode_by_inst\b|\.batch\b|\.ready\b|\.waiting\b|\.inbound\b|\.reserved\b|\.batch_ctx\b|\.waiting_tokens\b",
     "live decode-instance state; the router sees it only through the stale view (view.dec_*)"),
    (r"\bsim\.requests\b", "the trace (future arrivals)"),
    (r"\bimport\s+(os|subprocess|socket)\b|(?<![\w.])open\(", "I/O from a policy"),
]


def check_policy_source(src: str) -> list[str]:
    errs = []
    for i, line in enumerate(src.splitlines(), 1):
        code = line.split("#", 1)[0]
        for pat, why in FORBIDDEN:
            if re.search(pat, code):
                errs.append(f"line {i}: `{line.strip()}` -- {why}")
    return errs


def load_suite(suite: str) -> tuple[dict, dict, list[int]]:
    with open(SUITES[suite]) as fh:
        doc = yaml.safe_load(fh)
    base = {"seed": doc["seed"]} if "seed" in doc else {}
    return base, doc["scenarios"], list(doc.get("ecmp_salts", [0]))


def suite_hash(suite: str) -> str:
    return hashlib.sha1(SUITES[suite].read_bytes()).hexdigest()[:12]


def _run_one(args):
    base, name, over, policy, req_csv, salt = args
    over = deep_merge(over, {"network": {"ecmp_salt": salt}})
    cfg = load_config(overrides=deep_merge(deep_merge(base, over), {"router": {"policy": policy}}))
    t0 = time.time()
    sim = Simulation(cfg).run()
    s = summarize(sim)
    s["wall_s"] = time.time() - t0
    if req_csv:
        write_requests_csv(sim.requests, Path(req_csv))
    return name, s


def _average(runs: list[dict]) -> dict:
    """Average numeric metrics over ECMP salts (counts are summed)."""
    out = {}
    for k, v in runs[0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vals = [r[k] for r in runs]
            out[k] = sum(vals) if k.startswith("n_") else sum(vals) / len(vals)
        else:
            out[k] = v
    out["per_salt_second_mean"] = [r["second_mean"] for r in runs]
    out["per_salt_second_p99"] = [r["second_p99"] for r in runs]
    return out


def run_suite(policy: str, suite: str = "dev", jobs: int = 16, req_dir: Path | None = None,
              only: list[str] | None = None) -> dict[str, dict]:
    """Run ``policy`` (a built-in name or a .py path) on every scenario, once
    per ECMP salt in the suite's ``ecmp_salts``, and average over salts.
    Per-request CSVs are written for the first salt only."""
    base, scen, salts = load_suite(suite)
    if only:
        scen = {k: v for k, v in scen.items() if k in only}
    work = [(base, n, o, policy, str(req_dir / f"{n}.csv") if (req_dir and i == 0) else None, salt)
            for n, o in scen.items() for i, salt in enumerate(salts)]
    runs: dict[str, list] = {n: [] for n in scen}
    errors: dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=min(jobs, len(work))) as ex:
        futs = [(ex.submit(_run_one, w), w[1], w[5]) for w in work]
        for fut, name, salt in futs:
            try:
                n, s = fut.result(timeout=SCENARIO_TIMEOUT_S)
                runs[n].append(s)
            except FutTimeout:
                errors[name] = f"timeout after {SCENARIO_TIMEOUT_S}s (salt {salt})"
            except Exception as e:  # noqa: BLE001 - report any policy crash
                errors[name] = f"{type(e).__name__}: {e} (salt {salt})"
    return {n: ({"error": errors[n]} if n in errors else _average(runs[n])) for n in scen}


def refs(suite: str) -> dict:
    """Early / late baseline results for a suite, cached in refs.json."""
    cache = json.loads(REFS.read_text()) if REFS.exists() else {}
    h = suite_hash(suite)
    if cache.get(suite, {}).get("hash") != h:
        cache[suite] = {"hash": h, **{p: run_suite(p, suite) for p in ("early", "late", "threshold")}}
        REFS.write_text(json.dumps(cache, indent=1, sort_keys=True))
    return cache[suite]


def score(results: dict[str, dict], ref: dict) -> tuple[float, dict[str, float]]:
    per = {}
    for name, s in results.items():
        e, l = ref["early"][name], ref["late"][name]
        if "error" in s or s["n_second_token"] < s["n_requests"]:
            per[name] = math.inf
            continue
        rm = s["second_mean"] / min(e["second_mean"], l["second_mean"])
        rp = s["second_p99"] / min(e["second_p99"], l["second_p99"])
        per[name] = math.sqrt(rm * rp)
    total = math.exp(sum(math.log(v) for v in per.values()) / len(per)) if all(map(math.isfinite, per.values())) else math.inf
    return total, per


def table(results: dict[str, dict], per: dict[str, float], ref: dict) -> str:
    lines = [f"{'scenario':<26}{'ratio':>7}{'mean':>8}{'p99':>8}{'early m/p99':>15}{'late m/p99':>15}"
             f"{'fr_early':>9}{'exposed':>8}{'memwait':>8}{'rho_med':>8}"]
    for name, s in results.items():
        e, l = ref["early"][name], ref["late"][name]
        if "error" in s:
            lines.append(f"{name:<26}  ERROR {s['error']}")
            continue
        lines.append(
            f"{name:<26}{per[name]:>7.3f}{s['second_mean']:>8.3f}{s['second_p99']:>8.2f}"
            f"{e['second_mean']:>8.3f}/{e['second_p99']:<6.2f}{l['second_mean']:>8.3f}/{l['second_p99']:<6.2f}"
            f"{s['frac_early']:>9.2f}{s['exposed_mean']:>8.3f}{s['mem_wait_mean']:>8.3f}{s['rho_est_median']:>8.2f}")
    return "\n".join(lines)


def results_csv(results: dict[str, dict], per: dict[str, float], path: Path) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "ratio", *COLUMNS, "error"])
        for name, s in results.items():
            w.writerow([name, per.get(name), *(s.get(c, "") for c in COLUMNS), s.get("error", "")])

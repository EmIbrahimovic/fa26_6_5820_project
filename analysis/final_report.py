"""Report for the follow-up experiment batch (configs/final/*.yaml).

  python -m analysis.final_report [--results results/final] [--out reports/final_experiments.html]

For every experiment with a results/final/<name>/summary.csv it compares the
binding policies the experiment ran, cell by cell, paired within each
replicate (same requests, same background traffic), and puts 95% confidence
intervals on the relative differences:

* late, prefill-start (jit), threshold and deadline vs early;
* deadline vs late; jit and deadline vs the better of early and late *in that
  replicate* (does the policy beat both?). "deadline" in the report is the
  memory-aware policy (deadline_mem); plain deadline binding is shown as
  "deadline, no memory check";
* with ``reference: {key: value}`` in the experiment file, every cell vs the
  cell with that value (e.g. deadline margin 1.0 and 3.0 vs 1.5).

Experiments that sweep decode memory (``instances.decode_kv_capacity_gb``)
also get a latency-vs-memory chart and the smallest swept memory at which
each policy stays within 10% of the best latency at the largest memory.

Replicates: disjoint trace windows (``workload.skip``) when the experiment has
them, averaged over seeds within a window, t interval over windows; otherwise
seeds, t interval over seeds. A difference counts only when its interval
excludes zero.

Also writes results/final/<name>/analysis.csv with every number in the tables.
"""
from __future__ import annotations

import argparse
import csv
import html
import math
import statistics
from collections import defaultdict
from pathlib import Path

import yaml

from analysis.make_report import CSS, JS, value_label
from sim.config import ROOT

POLICY_NAMES = {"early": "early", "late": "late", "threshold": "threshold", "jit": "prefill-start",
                "deadline": "deadline, no memory check", "deadline_mem": "deadline"}
# (key, policy, reference, metric); reference "best" = the better of early and
# late in the same replicate.
COMPS = [
    ("late_vs_early", "late", "early", "second_mean"),
    ("jit_vs_early", "jit", "early", "second_mean"),
    ("thr_vs_early", "threshold", "early", "second_mean"),
    ("jit_vs_late", "jit", "late", "second_mean"),
    ("jit_vs_best", "jit", "best", "second_mean"),
    ("dl_vs_early", "deadline", "early", "second_mean"),
    ("dl_vs_late", "deadline", "late", "second_mean"),
    ("dl_vs_best", "deadline", "best", "second_mean"),
    ("dm_vs_early", "deadline_mem", "early", "second_mean"),
    ("dm_vs_late", "deadline_mem", "late", "second_mean"),
    ("dm_vs_best", "deadline_mem", "best", "second_mean"),
    ("late_vs_early_p99", "late", "early", "second_p99"),
    ("jit_vs_early_p99", "jit", "early", "second_p99"),
    ("dl_vs_early_p99", "deadline", "early", "second_p99"),
    ("dm_vs_early_p99", "deadline_mem", "early", "second_p99"),
]
NAN3 = (math.nan, math.nan, math.nan)
METRICS = ("second_mean", "second_p99", "ttft_mean", "decision_age_mean", "mem_hold_pre_mean",
           "rho_est_median", "frac_cross", "bg_carried_load", "n_requests", "mem_wait_mean",
           "prefill_queue_mean", "exposed_mean", "decode_util")
CAP_KEY = "instances.decode_kv_capacity_gb"
CAP_TOL = 0.10  # "memory needed": within 10% of the best latency at the largest memory
REP_KEYS = ("seed", "workload.skip")
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228, 11: 2.201, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}
LABELS = {
    "variant": "Variant",
    "workload.target_rps": "Rate (req/s)",
    "workload.rate": "Rate (req/s)",
    "workload.rate_scale": "Rate ×",
    "workload.arrival_cv": "Arrival gap CV",
    "network.oversubscription": "Oversub.",
    "background.load": "Background",
    "background.duty_cycle": "Bg duty cycle",
    "background.period_s": "Bg period (s)",
    "cluster.placement": "Placement",
    "router.staleness_s": "Staleness (s)",
    "instances.decode_kv_capacity_gb": "Decode KV (GB)",
    "instances.prefill_chunk_tokens": "Chunk budget",
    "router.deadline_margin": "Deadline margin",
}
# Extra per-experiment columns: (summary metric, header, policy, format)
EXTRA = {
    "placement": [("frac_cross", "Cross-rack transfers, late", "late", "pct"),
                  ("frac_cross", "Cross-rack transfers, prefill-start", "jit", "pct")],
    "bursty_background": [("bg_carried_load", "Background carried", "early", "pct")],
    "memory_pressure": [("n_requests", "Requests kept", "early", "int"),
                        ("mem_wait_mean", "Memory wait, early (s)", "early", "s"),
                        ("mem_wait_mean", "Memory wait, late (s)", "late", "s"),
                        ("mem_wait_mean", "Memory wait, deadline (s)", "deadline_mem", "s")],
    "arrival_burstiness": [("prefill_queue_mean", "Prefill queue, mean (s)", "early", "s")],
    "long_context": [("n_requests", "Requests kept", "early", "int"),
                     ("mem_wait_mean", "Memory wait, early (s)", "early", "s"),
                     ("mem_wait_mean", "Memory wait, deadline (s)", "deadline_mem", "s"),
                     ("exposed_mean", "Exposed transfer, late (s)", "late", "s"),
                     ("exposed_mean", "Exposed transfer, deadline (s)", "deadline_mem", "s")],
    "lean_decode": [("mem_wait_mean", "Memory wait, early (s)", "early", "s"),
                    ("mem_wait_mean", "Memory wait, deadline (s)", "deadline_mem", "s"),
                    ("exposed_mean", "Exposed transfer, late (s)", "late", "s"),
                    ("exposed_mean", "Exposed transfer, deadline (s)", "deadline_mem", "s"),
                    ("decode_util", "Decode utilisation, early", "early", "pct")],
    "deadline_margin": [("exposed_mean", "Exposed transfer (s)", "deadline", "s"),
                        ("mem_wait_mean", "Memory wait (s)", "deadline", "s")],
}

# Written after reading the results: one paragraph per experiment, and the
# headline list at the top. Experiments without an entry show only the numbers.
FINDINGS: dict[str, str] = {
    "replicate_code": "Late binding is slower than early in all four settings, by 8.1–12.2%, although most "
    "transfers cannot keep up with prefill (rho well below 1). Prefill-start binding is within 1% of early; "
    "threshold is 7.9–11.8% slower. Deadline binding is within 1.1% of early and 6.5–10.0% faster than late, "
    "and holds decode memory for 0.3–0.6 s before the first token instead of early's 1.8–3.1 s.",
    "replicate_mooncake": "Late is 28.7–46.1% slower than early, and threshold 3.9–25.4% slower. Deadline is "
    "20–31% faster than late and within 3.3% of early; at 4:1 it is significantly behind early by 1.4% and "
    "3.3%. A likely cause: binding later leaves less slack when a congested path slows down.",
    "placement": "Rack-mixed placement puts late within 0.9% of early and threshold within 0.1%, and at 8:1 "
    "it nearly halves second-token latency (5.91 s to 3.19 s). Where prefill and decode sit matters more than "
    "when the router binds.",
    "bursty_background": "Late is 10.7–13.5% slower than early whatever the on/off pattern of the background "
    "traffic: burstier competing traffic does not reward late binding's fresher choice.",
    "staleness": "Late is 7.3–9.0% slower than early for every snapshot age from 0 to 1 s. A stale view is "
    "not what keeps late behind, and a fresher one does not rescue it.",
    "arrival_burstiness": "Late is slower than early at every burstiness level: 51.8% with Poisson arrivals, "
    "24.2% at gap CV 4 and 19.6% at CV 12. Bursty arrivals narrow the gap but never close it.",
    "fidelity": "Late stays 12.1–12.4% slower than early with half-efficient streaming, a 10 ms pull handshake "
    "or 4 NICs per transfer. Only a full 8-NIC fabric closes the gap (+1.6%), as in the placement experiment.",
    "memory_pressure": "With 20 GB of decode memory per instance at twice the trace rate, early binding waits "
    "4.1 s on average for memory and late beats it by 28.8%. Deadline binding beats both: 41.9% faster than "
    "early and 18.5% [12.0, 25.1] faster than late (p99 21.8% lower than early). In the other three settings "
    "it is within 3.1% of early.",
    "long_context": "With 8 decode instances memory never binds (early waits at most 0.5 s, at 25 GB): early, "
    "prefill-start and deadline are within 1.7% of each other and late is 3.7% slower, since on a fast path "
    "the transfer early binding hides is short. With 4 decode instances memory binds below 50 GB. At 25 GB "
    "early waits 5.0 s for memory and is 35% slower than late, while deadline is 37.7% faster than early and "
    "4.1% [3.8, 4.4] faster than late. To stay within 10% of the best, early needs 50 GB per decode instance; "
    "late and deadline need 25 GB.",
    "lean_decode": "Fast network: with 80 GB or more all policies are within 4.5% of each other. At 50 GB early "
    "waits 0.70 s for memory and is 27% slower than late, while deadline beats both (29.7% faster than early, "
    "3.4% [1.4, 5.3] faster than late, p99 halved). Congested network: with ample memory early and deadline "
    "lead and late is about 20% slower. At 50 GB deadline beats both by 21% [16, 26], and at 25 GB it ties "
    "late. Without the memory check, deadline binding loses to late by 22–24% at 25–35 GB on the congested "
    "network: the transfer is longer than prefill, so it binds at prefill start, holds memory through prefill "
    "and queues for memory that is not free.",
    "deadline_margin": "The safety margin barely matters. A margin of 1.0 is within 0.3% of 1.5; 3.0 is 1.4% "
    "slower on the fast network and 4.1% slower (not significant) on the congested one. (Deadline binding "
    "without the memory check, at 50 GB.)",
}
HEADLINES: list[str] = [
    "<b>Early binding beats late on latency wherever decode memory is plentiful</b>: by 8–12% on the Azure "
    "code trace and 20–46% on Mooncake, even though most transfers cannot keep up with prefill (rho well below "
    "1). The original hypothesis, that early wins only while rho ≥ 1, does not hold, and a rho-threshold "
    "rule is 4–25% slower than plain early.",
    "<b>Early binding's cost is decode memory.</b> It reserves the request's KV memory through prefill "
    "queueing and prefill: 1.2–1.4× the decode memory-time of late binding on the Mooncake traces "
    "(<code>analysis/math_model.py</code>). When memory is tight, late beats early by up to 35%, and early "
    "needs twice the decode memory (50 vs 25 GB per instance) to stay within 10% of the best.",
    "<b>Deadline binding gets both.</b> It streams from prefill end minus 1.5 estimated transfer times, but "
    "only into free decode memory; otherwise it binds at prefill end. Across 32 settings it beats the better "
    "of early and late in 11, ties in 17, and is behind in 4, by at most 3.3%. Where memory is tight it beats "
    "both by up to 21% (and early by up to 42%).",
    "<b>The memory check is what makes it work</b>: without it, deadline binding loses to late by 22–24% when "
    "memory is saturated on a congested network.",
    "<b>Layout matters more than binding time.</b> Rack-mixed placement or a full 8-NIC fabric puts all policies "
    "within about 1–2% and halves second-token latency at 8:1 oversubscription. A router that ignored "
    "committed-but-not-started transfers made early binding about 11% slower, a bigger effect than most early-vs-late gaps.",
]


# --- statistics ---------------------------------------------------------------
def t95(df: int) -> float:
    if df in T95:
        return T95[df]
    return T95[max(d for d in T95 if d <= df)] if df >= 1 else math.inf


def mean_ci(xs: list[float]) -> tuple[float, float, float]:
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, math.nan, math.nan
    h = t95(len(xs) - 1) * statistics.stdev(xs) / math.sqrt(len(xs))
    return m, m - h, m + h


def side(ci: tuple[float, float, float]) -> str:
    """'lower' if the whole interval is below zero, 'higher' if above, else 'tie'."""
    _, lo, hi = ci
    if hi < 0:
        return "lower"
    if lo > 0:
        return "higher"
    return "tie"


def num(v: str):
    if v in ("", None):
        return None
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() else f


def policies(exp: dict) -> list[str]:
    return list(exp["grid"]["router.policy"])


def analyse(exp: dict, rows: list[dict]) -> tuple[list[str], list[dict], str]:
    grid = exp["grid"]
    pols = policies(exp)
    cell_keys = (["variant"] if exp.get("variants") else []) + \
        [k for k in grid if k not in REP_KEYS and k != "router.policy"]
    windows = "workload.skip" in grid and len(grid["workload.skip"]) > 1
    unit_kind = "trace windows" if windows else "seeds"

    runs: dict = defaultdict(dict)
    for r in rows:
        cell = tuple(r.get(k) for k in cell_keys)
        runs[(cell, r.get("workload.skip"), r.get("seed"))][r["router.policy"]] = r
    by_cell: dict = defaultdict(list)
    for (cell, win, seed), pol in runs.items():
        if all(p in pol for p in pols):
            by_cell[cell].append((win, seed, pol))
    ref_key, ref_val = next(iter((exp.get("reference") or {None: None}).items()))
    ref_idx = cell_keys.index(ref_key) if ref_key in cell_keys else None

    order = {k: {v: i for i, v in enumerate(([v["label"] for v in exp["variants"]] if k == "variant" else grid[k]))}
             for k in cell_keys}
    cells = []
    for cell in sorted(by_cell, key=lambda c: tuple(order[k].get(v, 99) for k, v in zip(cell_keys, c))):
        reps = by_cell[cell]
        d: dict = {"cell": dict(zip(cell_keys, cell)), "n_runs": len(reps)}
        for p in pols:
            for m in METRICS:
                vals = [x[2][p][m] for x in reps if isinstance(x[2][p].get(m), (int, float))]
                d[f"{p}.{m}"] = statistics.fmean(vals) if vals else math.nan

        def units(f):
            """Per-replicate values of f(policy rows), reduced to independent units."""
            if windows:
                g = defaultdict(list)
                for w, s, pol in reps:
                    g[w].append(f(pol))
                return [statistics.fmean(v) for v in g.values()]
            return [f(pol) for _, _, pol in reps]

        def rel(a, b, metric):
            if b == "best":
                return lambda pol: pol[a][metric] / min(pol["early"][metric], pol["late"][metric]) - 1
            return lambda pol: pol[a][metric] / pol[b][metric] - 1

        for key, a, b, metric in COMPS:
            need = (a, "early", "late") if b == "best" else (a, b)
            d[key] = mean_ci(units(rel(a, b, metric))) if all(p in pols for p in need) else NAN3
        d["late_faster"] = (sum(pol["late"]["second_mean"] < pol["early"]["second_mean"] for _, _, pol in reps)
                            if {"early", "late"} <= set(pols) else None)
        d["n_units"] = len(units(lambda pol: 0.0))

        # vs the reference cell (same cell with ref_key = ref_val), paired by replicate
        d["vs_ref"] = NAN3
        if ref_idx is not None and cell[ref_idx] != ref_val:
            ref_cell = cell[:ref_idx] + (ref_val,) + cell[ref_idx + 1:]
            ref = {(w, sd): pol for w, sd, pol in by_cell.get(ref_cell, [])}
            pairs = [(w, sd, pol, ref[(w, sd)]) for w, sd, pol in reps if (w, sd) in ref]
            if pairs:
                p0 = pols[0]
                vals = defaultdict(list)
                for w, sd, pol, rp in pairs:
                    vals[w if windows else sd].append(pol[p0]["second_mean"] / rp[p0]["second_mean"] - 1)
                d["vs_ref"] = mean_ci([statistics.fmean(v) for v in vals.values()])
        cells.append(d)
    return cell_keys, cells, unit_kind


def write_csv(path: Path, cell_keys: list[str], cells: list[dict]) -> None:
    comps = [k for k, *_ in COMPS] + ["vs_ref"]
    metrics = sorted({k for d in cells for k in d if "." in k})
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cell_keys + ["n_runs", "n_units", "late_faster"] + metrics +
                   [f"{c}_{s}" for c in comps for s in ("mean", "lo", "hi")])
        for d in cells:
            w.writerow([d["cell"][k] for k in cell_keys] + [d["n_runs"], d["n_units"], d["late_faster"]] +
                       [d.get(m, math.nan) for m in metrics] + [x for c in comps for x in d[c]])


# --- formatting ---------------------------------------------------------------
def esc(x) -> str:
    return html.escape(str(x))


def pct(v: float) -> str:
    return "–" if v is None or math.isnan(v) else f"{v * 100:+.1f}%"


def fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if kind == "pct":
        return f"{v * 100:.0f}%"
    if kind == "int":
        return f"{v:,.0f}"
    return f"{v:.2f}"


def cell_label(key: str, v) -> str:
    if key == "variant":
        return str(v)
    if key == "cluster.placement":
        return str(v).replace("_", " ")
    if key == "workload.rate_scale":
        return f"{fmt_g(v)}×"
    if key == "instances.decode_kv_capacity_gb":
        return f"{fmt_g(v)} GB"
    return value_label(key, v)


UNITS = {  # chart row labels need units; tables have headers instead
    "workload.target_rps": "{} req/s", "workload.rate": "{} req/s", "workload.arrival_cv": "gap CV {}",
    "background.load": "bg {}", "background.duty_cycle": "duty {}", "background.period_s": "period {} s",
    "router.staleness_s": "{} s stale",
}


def chart_label(key: str, v) -> str:
    text = cell_label(key, v)
    return UNITS[key].format(text) if key in UNITS else text


def fmt_g(v) -> str:
    return f"{float(v):g}"


def ci_html(ci, good_when="lower") -> str:
    m, lo, hi = ci
    s = side(ci)
    cls = "sig" if s != "tie" else "ns"
    body = pct(m) if math.isnan(lo) else f'{pct(m)} <span class="sub">[{pct(lo)}, {pct(hi)}]</span>'
    return f'<td class="{cls}">{body}</td>'


def verdict(d, pols) -> str:
    parts = []
    if {"early", "late"} <= set(pols):
        s = side(d["late_vs_early"])
        parts.append({"lower": "late faster", "higher": "early faster", "tie": "no clear winner"}[s])
    dkey = "dm_vs_best" if "deadline_mem" in pols else "dl_vs_best" if "deadline" in pols else None
    if dkey and {"early", "late"} <= set(pols):
        s = side(d[dkey])
        parts.append({"lower": "deadline beats both", "higher": "deadline behind the better one",
                      "tie": "deadline ties the better one"}[s])
    elif "jit" in pols and {"early", "late"} <= set(pols):
        if side(d["jit_vs_best"]) == "lower":
            parts.append("prefill-start beats both")
        elif side(d["jit_vs_early"]) == "lower":
            parts.append("prefill-start beats early")
    if not math.isnan(d["vs_ref"][0]):
        s = side(d["vs_ref"])
        parts.append({"lower": "faster than reference", "higher": "slower than reference",
                      "tie": "same as reference"}[s])
    return " · ".join(parts)


# --- chart: paired difference vs early, with 95% CI -----------------------------
def forest_svg(name: str, cell_keys: list[str], cells: list[dict], pols: list[str]) -> str:
    dl = ("dm_vs_early", "deadline", "s3", "deadline_mem") if "deadline_mem" in pols else \
        ("dl_vs_early", "deadline, no memory check", "s3", "deadline")
    series = [(k, n, c) for k, n, c, p in [("late_vs_early", "late", "s2", "late"),
                                           ("jit_vs_early", "prefill-start", "s4", "jit"), dl]
              if p in pols and "early" in pols]
    if not series:
        return ""
    vals = []
    for d in cells:
        for key, _, _ in series:
            m, lo, hi = d[key]
            vals += [x for x in (m, lo, hi) if not math.isnan(x)]
    if not vals:
        return ""
    lo_v, hi_v = min(vals + [0.0]), max(vals + [0.0])
    step = nice_step((hi_v - lo_v) / 5 or 0.05)
    lo_v = math.floor(lo_v / step) * step
    hi_v = math.ceil(hi_v / step) * step
    W, label_w, mr, mt = 760, 230, 20, 30
    row_h = 24 + 10 * len(series)
    pw = W - label_w - mr
    H = mt + row_h * len(cells) + 34
    x = lambda v: label_w + (v - lo_v) / (hi_v - lo_v) * pw
    out = [f'<svg class="forest" viewBox="0 0 {W} {H}" role="img" aria-labelledby="{name}-ft">',
           f'<title id="{name}-ft">Second-token mean of each policy relative to early, '
           f'with 95% confidence intervals, per setting</title>']
    for i in range(round((hi_v - lo_v) / step) + 1):
        t = lo_v + i * step
        t = 0.0 if abs(t) < step / 1000 else t  # no "-0%" from float error
        out.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{mt - 6}" y2="{H - 28}"/>')
        out.append(f'<text class="tick" x="{x(t):.1f}" y="{H - 14}" text-anchor="middle">{t * 100:+.0f}%</text>')
    out.append(f'<line class="zero" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{mt - 10}" y2="{H - 28}"/>')
    out.append(f'<text class="axis-label" x="{x(0):.1f}" y="{mt - 14}" text-anchor="middle">early</text>')
    out.append(f'<text class="axis-label" x="{label_w}" y="{H - 1}">← faster than early</text>')
    out.append(f'<text class="axis-label" x="{W - mr}" y="{H - 1}" text-anchor="end">slower than early →</text>')
    for i, d in enumerate(cells):
        yc = mt + row_h * i + row_h / 2
        lab = " · ".join(chart_label(k, d["cell"][k]) for k in cell_keys)
        out.append(f'<text class="row-label" x="{label_w - 10}" y="{yc + 4:.1f}" text-anchor="end">{esc(lab)}</text>')
        for j, (key, sname, cls) in enumerate(series):
            m, lo, hi = d[key]
            y = yc + (j - (len(series) - 1) / 2) * 10
            if not math.isnan(lo):
                out.append(f'<line class="ci {cls}" x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
            out.append(f'<circle class="pt {cls}" cx="{x(m):.1f}" cy="{y:.1f}" r="4.5"/>')
            tip = f"{lab} — {sname} vs early: {pct(m)}" + ("" if math.isnan(lo) else f" (95% CI {pct(lo)} to {pct(hi)})")
            x0 = x(lo) if not math.isnan(lo) else x(m) - 8
            x1 = x(hi) if not math.isnan(hi) else x(m) + 8
            out.append(f'<rect class="hit" x="{min(x0, x(m) - 8):.1f}" y="{y - 6:.1f}" '
                       f'width="{max(x1, x(m) + 8) - min(x0, x(m) - 8):.1f}" height="12" data-tip="{esc(tip)}"/>')
    out.append("</svg>")
    legend = ('<div class="legend">' + "".join(f'<span><i class="sw {c}"></i>{n} vs early</span>' for _, n, c in series) +
              '<span class="muted">dot = mean, bar = 95% CI</span></div>')
    return f'<figure class="forest-fig">{legend}{"".join(out)}</figure>'


def nice_step(raw: float) -> float:
    exp10 = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * exp10 >= raw:
            return m * exp10
    return 10 * exp10


# --- sections -----------------------------------------------------------------
TABLE_COMPS = [
    ("late_vs_early", "Late vs early"),
    ("jit_vs_early", "Prefill-start vs early"),
    ("jit_vs_best", "Prefill-start vs best of early, late"),
    ("thr_vs_early", "Threshold vs early"),
    ("dm_vs_early", "Deadline vs early"),
    ("dm_vs_late", "Deadline vs late"),
    ("dm_vs_best", "Deadline vs best of early, late"),
    ("dl_vs_early", "Deadline, no memory check, vs early"),
    ("dl_vs_late", "Deadline, no memory check, vs late"),
    ("dl_vs_best", "Deadline, no memory check, vs best of early, late"),
    ("late_vs_early_p99", "Late vs early, p99"),
    ("dl_vs_early_p99", "Deadline, no memory check, vs early, p99"),
    ("dm_vs_early_p99", "Deadline vs early, p99"),
]
# With the memory-aware deadline present, keep only the no-check variant's
# comparison with the better of early and late (the ablation).
HIDE_WITH_DM = {"dl_vs_early", "dl_vs_late", "dl_vs_early_p99", "jit_vs_best"}
STREAMING = ("early", "jit", "deadline", "deadline_mem")


def table(exp: dict, cell_keys: list[str], cells: list[dict]) -> str:
    name, pols = exp["name"], policies(exp)
    extra = EXTRA.get(name, [])
    hide = HIDE_WITH_DM if "deadline_mem" in pols else {"jit_vs_best"} if "deadline" in pols else set()
    comps = [(k, h) for k, h in TABLE_COMPS if any(not math.isnan(d[k][0]) for d in cells) and k not in hide]
    stream = [p for p in STREAMING if p in pols]
    has_ref = any(not math.isnan(d["vs_ref"][0]) for d in cells)
    names = " / ".join(POLICY_NAMES[p] for p in pols)
    head = "".join(f"<th>{esc(LABELS.get(k, k))}</th>" for k in cell_keys)
    out = ['<div class="table-wrap"><table class="num results"><thead><tr>', head,
           f'<th>Second-token mean (s)<br><span class="sub">{esc(names)}</span></th>']
    for k, h in comps:
        out.append(f'<th>{esc(h)}<br><span class="sub">mean [95% CI]</span></th>')
        if k == "late_vs_early":
            out.append('<th>Late faster<br><span class="sub">replicates</span></th>')
    if has_ref:
        (rk, rv), = exp["reference"].items()
        out.append(f'<th>vs {esc(LABELS.get(rk, rk).lower())} {esc(rv)}<br><span class="sub">mean [95% CI]</span></th>')
    if stream:
        sn = " / ".join(POLICY_NAMES[p] for p in stream)
        out += [f'<th>Decision age at transfer, s<br><span class="sub">{esc(sn)}</span></th>',
                f'<th>Memory held before 1st token, s<br><span class="sub">{esc(sn)}</span></th>']
    out.append('<th>TTFT mean (s)</th>')
    out += [f"<th>{esc(h)}</th>" for _, h, _, _ in extra]
    out.append("<th>Verdict</th></tr></thead><tbody>")
    for d in cells:
        tds = "".join(f"<td>{esc(cell_label(k, d['cell'][k]))}</td>" for k in cell_keys)
        means = " / ".join(f"{d[f'{p}.second_mean']:.2f}" for p in pols)
        row = [f"<tr>{tds}<td>{means}</td>"]
        for k, _ in comps:
            row.append(ci_html(d[k]))
            if k == "late_vs_early":
                row.append(f"<td>{d['late_faster']} / {d['n_runs']}</td>")
        if has_ref:
            row.append(ci_html(d["vs_ref"]) if not math.isnan(d["vs_ref"][0]) else '<td class="ns">reference</td>')
        if stream:
            for m in ("decision_age_mean", "mem_hold_pre_mean"):
                row.append("<td>" + " / ".join(f"{d[p + '.' + m]:.2f}" for p in stream) + "</td>")
        row.append(f"<td>{d[f'{pols[0]}.ttft_mean']:.2f}</td>")
        row += [f"<td>{fmt(d.get(f'{p}.{m}', math.nan), kind)}</td>" for m, _, p, kind in extra]
        row.append(f"<td class=\"verdict\">{esc(verdict(d, pols))}</td></tr>")
        out.append("".join(row))
    out.append("</tbody></table></div>")
    return "".join(out)


# --- decode memory sweeps: latency vs memory, and memory needed -------------------
CAP_SERIES = [("early", "s1"), ("late", "s2"), ("deadline_mem", "s3")]


def _cap_groups(cell_keys, cells):
    others = [k for k in cell_keys if k != CAP_KEY]
    groups: dict = {}
    for d in cells:
        groups.setdefault(tuple(d["cell"][k] for k in others), []).append(d)
    return others, {g: sorted(ds, key=lambda d: float(d["cell"][CAP_KEY])) for g, ds in groups.items()}


def memory_needed(ds: list[dict], pols: list[str]) -> dict:
    """Smallest swept memory from which (and above which) each policy's mean
    second-token latency stays within CAP_TOL of the best policy's at the
    largest memory. None = not even at the largest."""
    best = min(ds[-1][f"{p}.second_mean"] for p in pols)
    need = {}
    for p in pols:
        ok = None
        for d in reversed(ds):
            if d[f"{p}.second_mean"] <= (1 + CAP_TOL) * best:
                ok = float(d["cell"][CAP_KEY])
            else:
                break
        need[p] = ok
    return need


def _y_ticks(lo: float, hi: float, log: bool) -> list[float]:
    if log:
        cands = [m * 10 ** e for e in range(-1, 4) for m in (1, 2, 5)]
        return [t for t in cands if lo <= t <= hi]
    step = nice_step((hi - lo) / 4 or 0.5)
    t, out = math.ceil(lo / step) * step, []
    while t <= hi + 1e-9:
        out.append(round(t, 6))
        t += step
    return out


def capacity_block(exp: dict, cell_keys: list[str], cells: list[dict]) -> str:
    pols = policies(exp)
    if CAP_KEY not in cell_keys or "deadline_mem" not in pols:
        return ""
    name = exp["name"]
    others, groups = _cap_groups(cell_keys, cells)
    series = [(p, c) for p, c in CAP_SERIES if p in pols]
    vals = [d[f"{p}.second_mean"] for ds in groups.values() for d in ds for p, _ in series]
    lo, hi = min(vals), max(vals)
    log = hi / lo > 4
    if log:
        y0, y1 = lo / 1.15, hi * 1.15
    else:
        pad = (hi - lo) * 0.1 or 0.2
        y0, y1 = max(lo - pad, 0.0), hi + pad
    figs = []
    for gi, (g, ds) in enumerate(groups.items()):
        caps = [float(d["cell"][CAP_KEY]) for d in ds]
        W, H, ml, mr, mt, mb = 380, 260, 46, 70, 14, 44
        pw, ph = W - ml - mr, H - mt - mb
        lx0, lx1 = math.log(min(caps)), math.log(max(caps))
        X = lambda c: ml + (math.log(c) - lx0) / ((lx1 - lx0) or 1) * pw
        if log:
            Y = lambda v: mt + (1 - (math.log(v) - math.log(y0)) / (math.log(y1) - math.log(y0))) * ph
        else:
            Y = lambda v: mt + (1 - (v - y0) / (y1 - y0)) * ph
        title = " · ".join(chart_label(k, v) for k, v in zip(others, g)) or exp.get("title", name)
        sv = [f'<svg class="capchart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="{name}-cap{gi}">',
              f'<title id="{name}-cap{gi}">{esc(title)}: mean second-token latency against decode KV memory '
              f'per instance, one line per binding policy</title>']
        for t in _y_ticks(y0, y1, log):
            sv.append(f'<line class="grid" x1="{ml}" x2="{ml + pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>')
            sv.append(f'<text class="tick" x="{ml - 6}" y="{Y(t) + 3:.1f}" text-anchor="end">{t:g}</text>')
        for c in caps:
            anchor = "end" if c == max(caps) else "middle"  # keep the last label clear of the line-end labels
            sv.append(f'<text class="tick" x="{X(c):.1f}" y="{mt + ph + 14}" text-anchor="{anchor}">{c:g}</text>')
        sv.append(f'<text class="axis-label" x="{ml + pw / 2}" y="{H - 8}" text-anchor="middle">'
                  f'Decode KV memory per instance, GB (log scale)</text>')
        sv.append(f'<text class="axis-label" x="4" y="{mt - 2}">s{" (log)" if log else ""}</text>')
        ends = []
        for p, cls in series:
            pts = [(X(c), Y(d[f"{p}.second_mean"])) for c, d in zip(caps, ds)]
            sv.append(f'<polyline class="line {cls}" fill="none" points="' +
                      " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
            for (a, b), c, d in zip(pts, caps, ds):
                sv.append(f'<circle class="dot {cls}" cx="{a:.1f}" cy="{b:.1f}" r="4"/>')
                tip = (f"{title} — {POLICY_NAMES[p]} at {c:g} GB: {d[f'{p}.second_mean']:.2f} s mean "
                       f"second-token latency; memory wait {d[f'{p}.mem_wait_mean']:.2f} s")
                sv.append(f'<circle class="hit" cx="{a:.1f}" cy="{b:.1f}" r="10" data-tip="{esc(tip)}"/>')
            ends.append([pts[-1][1], POLICY_NAMES[p]])
        ends.sort()
        for i in range(1, len(ends)):  # keep line-end labels 12 px apart ...
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 12)
        over = ends[-1][0] - (mt + ph - 6)  # ... and above the x-axis labels
        if over > 0:
            for e in ends:
                e[0] -= over
        for yv, lab in ends:
            sv.append(f'<text class="end-label" x="{ml + pw + 12}" y="{yv + 4:.1f}">{esc(lab)}</text>')
        sv.append("</svg>")
        figs.append(f'<figure class="cap-fig"><figcaption>{esc(title)}</figcaption>{"".join(sv)}</figure>')
    legend = ('<div class="legend">' + "".join(f'<span><i class="sw {c}"></i>{POLICY_NAMES[p]}</span>'
                                               for p, c in series) +
              '<span class="muted">mean second-token latency over replicates</span></div>')
    # memory needed table
    head = "".join(f"<th>{esc(LABELS.get(k, k))}</th>" for k in others)
    rows = []
    for g, ds in groups.items():
        need = memory_needed(ds, pols)
        cells_html = []
        for p in pols:
            v = need[p]
            txt = (f"> {max(float(d['cell'][CAP_KEY]) for d in ds):g} GB" if v is None else
                   f"≤ {v:g} GB" if v == float(ds[0]["cell"][CAP_KEY]) else f"{v:g} GB")
            cells_html.append(f"<td>{txt}</td>")
        rows.append("<tr>" + "".join(f"<td>{esc(cell_label(k, v))}</td>" for k, v in zip(others, g)) +
                    "".join(cells_html) + "</tr>")
    need_tbl = ('<h3 class="subhead">Decode memory needed</h3>'
                f'<p class="note">Smallest swept memory per decode instance from which a policy stays within '
                f'{CAP_TOL * 100:.0f}% of the best policy\'s mean second-token latency at the largest memory '
                f'(and at every larger setting). "≤" = still within at the smallest memory tried.</p>'
                '<div class="table-wrap"><table class="num"><thead><tr>' + head +
                "".join(f"<th>{esc(POLICY_NAMES[p])}</th>" for p in pols) + "</tr></thead><tbody>" +
                "".join(rows) + "</tbody></table></div>")
    return f'<div class="cap-block">{legend}<div class="cap-grid">{"".join(figs)}</div>{need_tbl}</div>'


def setup_line(exp: dict) -> str:
    def flat(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from flat(v, f"{prefix}{k}.")
            else:
                yield f"{prefix}{k}", v
    base = ", ".join(f"<code>{esc(k)}={esc(v)}</code>" for k, v in flat(exp.get("base", {})))
    swept = ", ".join(f"<code>{esc(k)}</code> ∈ {{{esc(', '.join(str(x) for x in v))}}}"
                      for k, v in exp["grid"].items())
    var = ""
    if exp.get("variants"):
        var = "<br>Variants: " + "; ".join(
            f"<b>{esc(v['label'])}</b>" + (f" (<code>{esc(', '.join(f'{k}={x}' for k, x in v['set'].items()))}</code>)"
                                           if v.get("set") else "") for v in exp["variants"])
    return f'<p class="swept">Fixed: {base}.<br>Swept: {swept}.{var}</p>'


def section(exp: dict, cell_keys, cells, unit_kind, n_rows: int) -> str:
    name = exp["name"]
    finding = FINDINGS.get(name)
    take = f'<div class="takeaway"><h3>Result</h3><p>{finding}</p></div>' if finding else ""
    n_units = cells[0]["n_units"] if cells else 0
    return f"""
<section class="exp" id="{esc(name)}">
  <header class="exp-head">
    <p class="eyebrow">Experiment <code>{esc(name)}</code> · {n_rows} runs · {n_units} {unit_kind} per setting ·
    config <code>configs/final/{esc(exp['_file'])}</code></p>
    <h2>{esc(exp.get('title', name))}</h2>
    <p class="lede">{esc(exp.get('question', ''))}</p>
    {setup_line(exp)}
  </header>
  {take}
  {forest_svg(name, cell_keys, cells, policies(exp))}
  {capacity_block(exp, cell_keys, cells)}
  {table(exp, cell_keys, cells)}
</section>"""


EXTRA_CSS = """
:root { --series-4: #6a4ce2; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --series-4: #9887ef; } }
:root[data-theme="dark"] { --series-4: #9887ef; }
.sw.s4 { background: var(--series-4); }
svg.forest { background: var(--surface); border-radius: 6px; margin-top: 6px; }
svg .row-label { font-size: 11px; fill: var(--ink-2); }
svg .zero { stroke: var(--ink-2); stroke-width: 1.5; }
svg .ci { stroke-width: 2; stroke-linecap: round; }
svg .ci.s2 { stroke: var(--series-2); } svg .ci.s4 { stroke: var(--series-4); }
svg .pt { stroke: var(--surface); stroke-width: 2; }
svg .pt.s2 { fill: var(--series-2); } svg .pt.s4 { fill: var(--series-4); }
.forest-fig { margin: 14px 0 10px; }
.forest-fig .legend .sw { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: -1px; }
td.sig { font-weight: 600; } td.ns { color: var(--ink-3); }
td.verdict { text-align: left; white-space: normal; min-width: 24ch; }
.sw.s3 { background: var(--series-3); }
svg .line.s3 { stroke: var(--series-3); } svg .dot.s3 { fill: var(--series-3); }
svg .ci.s3 { stroke: var(--series-3); } svg .pt.s3 { fill: var(--series-3); }
svg .line { stroke-width: 2; stroke-linejoin: round; }
svg .dot.s1 { fill: var(--series-1); } svg .dot.s2 { fill: var(--series-2); }
svg .end-label { font-size: 11px; fill: var(--ink-2); }
.cap-grid { display: flex; flex-wrap: wrap; gap: 12px; margin: 8px 0 4px; }
.cap-fig { margin: 0; flex: 1 1 340px; max-width: 480px; }
.cap-fig figcaption { font-size: 13px; font-weight: 600; color: var(--ink-2); margin-bottom: 2px; }
svg.capchart { background: var(--surface); border-radius: 6px; width: 100%; height: auto; }
.cap-block { margin: 14px 0 10px; }
h3.subhead { font-size: 14px; margin: 14px 0 4px; }
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/final")
    ap.add_argument("--out", default="reports/final_experiments.html")
    args = ap.parse_args()
    res = Path(args.results)
    res = res if res.is_absolute() else ROOT / res

    parts, toc, total = [], [], 0
    for path in sorted((ROOT / "configs" / "final").glob("*.yaml")):
        exp = yaml.safe_load(path.read_text())
        exp["_file"] = path.name
        summ = res / exp["name"] / "summary.csv"
        if not summ.exists():
            print(f"skip {exp['name']}: no {summ}")
            continue
        with open(summ) as fh:
            rows = [{k: num(v) for k, v in r.items()} for r in csv.DictReader(fh)]
        cell_keys, cells, unit_kind = analyse(exp, rows)
        write_csv(res / exp["name"] / "analysis.csv", cell_keys, cells)
        total += len(rows)
        parts.append(section(exp, cell_keys, cells, unit_kind, len(rows)))
        toc.append(f'<li><a href="#{esc(exp["name"])}">{esc(exp.get("title", exp["name"]))}</a></li>')
        for d in cells:
            lab = ", ".join(f"{k.split('.')[-1]}={d['cell'][k]}" for k in cell_keys)
            shown = [(k, d[k]) for k in ("late_vs_early", "jit_vs_early", "dl_vs_best", "dm_vs_early",
                                         "dm_vs_late", "dm_vs_best", "vs_ref") if not math.isnan(d[k][0])]
            print(f"{exp['name']:16s} {lab:50s} " + "  ".join(
                f"{k} {m * 100:+6.1f} [{lo * 100:+6.1f},{hi * 100:+6.1f}]" for k, (m, lo, hi) in shown))
        if CAP_KEY in cell_keys and "deadline_mem" in policies(exp):
            _, groups = _cap_groups(cell_keys, cells)
            for g, ds in groups.items():
                print(f"{exp['name']:16s} memory needed {g}: {memory_needed(ds, policies(exp))}")

    heads = "".join(f"<li>{h}</li>" for h in HEADLINES)
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Follow-up experiments: when should the router bind?</title>
<style>{CSS}{EXTRA_CSS}</style></head><body>
<div class="page">
  <nav class="toc" aria-label="Contents"><p class="label">Contents</p><ol>
    <li><a href="#method">Method</a></li>{''.join(toc)}</ol></nav>
  <main>
    <header class="intro">
      <p class="eyebrow">6.5820 project · early vs. late decode binding · follow-up batch</p>
      <h1>Follow-up experiments</h1>
      <p class="lede">{len(parts)} experiments, {total} simulation runs. Policies:
      <b>early</b> (bind on arrival, stream KV), <b>late</b> (bind after prefill, send all KV),
      <b>threshold</b> (early iff estimated rho ≥ 1), <b>prefill-start</b> (bind when prefill starts,
      stream KV) and <b>deadline</b>: bind during prefill, one and a half estimated transfer times before it
      ends, and stream, but only if the chosen decode instance has free KV memory then; otherwise bind at
      prefill end like late. Without that memory check it is shown as <b>deadline, no memory check</b>.
      Not every experiment runs every policy.</p>
      {f'<ul class="summary-list">{heads}</ul>' if heads else ''}
    </header>
    <section id="method">
      <h2>Method</h2>
      <p>Metric: second-token latency (arrival to second token), the first token that needs the KV cache at
      the decode instance. Each setting is run over replicates: disjoint windows of the trace
      (<code>workload.skip</code>, each rescaled to the same mean arrival rate), or seeds for synthetic
      workloads (the count is given per experiment). Within a replicate every policy sees the same requests and the same background traffic, so
      policies are compared <em>paired</em>: we take, per replicate, a policy's mean ÷ early's mean − 1, and
      put a 95% t interval on the average over replicates (seeds within a window are averaged first, since
      they share requests). With three or four replicates the t multiplier is 4.30 or 3.18, so intervals are
      conservative.
      A difference is shown in bold only when its interval excludes zero.</p>
      <p>"Decision age" is the time from the binding decision to the first KV byte moving. "Memory held before
      first token" is how long decode KV memory is reserved before the request's first token exists.
      The crossover rule from the closed-form model: late binding beats early only when its path is at least
      1 / (1 − rho<sub>early</sub>) times faster (see <code>analysis/math_model.py</code>).</p>
    </section>
    {''.join(parts)}
    <p class="note">Generated by <code>python -m analysis.final_report</code> from <code>configs/final/*.yaml</code>
    and <code>{esc(args.results)}/*/summary.csv</code>. Per-setting numbers: <code>{esc(args.results)}/&lt;experiment&gt;/analysis.csv</code>.</p>
  </main>
</div>
<div id="tip" hidden></div>
<script>{JS}</script>
</body></html>
"""
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)
    print("wrote", out)


if __name__ == "__main__":
    main()

"""Report for the follow-up experiment batch (configs/final/*.yaml).

  python -m analysis.final_report [--results results/final] [--out reports/final_experiments.html]

For every experiment with a results/final/<name>/summary.csv it compares the
four binding policies cell by cell, paired within each replicate (same
requests, same background traffic), and puts 95% confidence intervals on the
relative differences:

* late vs early, prefill-start (jit) vs early, threshold vs early;
* jit vs the better of early and late *in that replicate* (does binding at
  prefill start beat both?).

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

POLICIES = ("early", "late", "threshold", "jit")
POLICY_NAMES = {"early": "early", "late": "late", "threshold": "threshold", "jit": "prefill-start"}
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
}
# Extra per-experiment columns: (summary metric, header, policy, format)
EXTRA = {
    "placement": [("frac_cross", "Cross-rack transfers, late", "late", "pct"),
                  ("frac_cross", "Cross-rack transfers, prefill-start", "jit", "pct")],
    "bursty_background": [("bg_carried_load", "Background carried", "early", "pct")],
    "memory_pressure": [("n_requests", "Requests kept", "early", "int"),
                        ("mem_wait_mean", "Memory wait, early (s)", "early", "s"),
                        ("mem_wait_mean", "Memory wait, late (s)", "late", "s")],
    "arrival_burstiness": [("prefill_queue_mean", "Prefill queue, mean (s)", "early", "s")],
}

# Written after reading the results: one paragraph per experiment, and the
# headline list at the top. Experiments without an entry show only the numbers.
FINDINGS: dict[str, str] = {}
HEADLINES: list[str] = []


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


def analyse(exp: dict, rows: list[dict]) -> tuple[list[str], list[dict], str]:
    grid = exp["grid"]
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
        if all(p in pol for p in POLICIES):
            by_cell[cell].append((win, seed, pol))

    order = {k: {v: i for i, v in enumerate(([v["label"] for v in exp["variants"]] if k == "variant" else grid[k]))}
             for k in cell_keys}
    cells = []
    for cell in sorted(by_cell, key=lambda c: tuple(order[k].get(v, 99) for k, v in zip(cell_keys, c))):
        reps = by_cell[cell]
        d: dict = {"cell": dict(zip(cell_keys, cell)), "n_runs": len(reps)}
        for p in POLICIES:
            for m in ("second_mean", "second_p99", "ttft_mean", "decision_age_mean", "mem_hold_pre_mean",
                      "rho_est_median", "frac_cross", "bg_carried_load", "n_requests", "mem_wait_mean",
                      "prefill_queue_mean"):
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

        def rel(a, b, metric="second_mean"):
            return lambda pol: pol[a][metric] / pol[b][metric] - 1

        d["late_vs_early"] = mean_ci(units(rel("late", "early")))
        d["jit_vs_early"] = mean_ci(units(rel("jit", "early")))
        d["thr_vs_early"] = mean_ci(units(rel("threshold", "early")))
        d["jit_vs_late"] = mean_ci(units(rel("jit", "late")))
        d["jit_vs_best"] = mean_ci(units(
            lambda pol: pol["jit"]["second_mean"] / min(pol["early"]["second_mean"], pol["late"]["second_mean"]) - 1))
        d["late_vs_early_p99"] = mean_ci(units(rel("late", "early", "second_p99")))
        d["jit_vs_early_p99"] = mean_ci(units(rel("jit", "early", "second_p99")))
        d["late_faster"] = sum(pol["late"]["second_mean"] < pol["early"]["second_mean"] for _, _, pol in reps)
        d["n_units"] = len(units(lambda pol: 0.0))
        cells.append(d)
    return cell_keys, cells, unit_kind


def write_csv(path: Path, cell_keys: list[str], cells: list[dict]) -> None:
    comps = ["late_vs_early", "jit_vs_early", "thr_vs_early", "jit_vs_late", "jit_vs_best",
             "late_vs_early_p99", "jit_vs_early_p99"]
    metrics = sorted(k for k in cells[0] if "." in k)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cell_keys + ["n_runs", "n_units", "late_faster"] + metrics +
                   [f"{c}_{s}" for c in comps for s in ("mean", "lo", "hi")])
        for d in cells:
            w.writerow([d["cell"][k] for k in cell_keys] + [d["n_runs"], d["n_units"], d["late_faster"]] +
                       [d[m] for m in metrics] + [x for c in comps for x in d[c]])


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


def verdict(d) -> str:
    s = side(d["late_vs_early"])
    v = {"lower": "late faster", "higher": "early faster", "tie": "no clear winner"}[s]
    js = side(d["jit_vs_best"])
    if js == "lower":
        v += " · prefill-start beats both"
    elif side(d["jit_vs_early"]) == "lower":
        v += " · prefill-start beats early"
    return v


# --- chart: paired difference vs early, with 95% CI -----------------------------
def forest_svg(name: str, cell_keys: list[str], cells: list[dict]) -> str:
    series = [("late_vs_early", "late", "s2"), ("jit_vs_early", "prefill-start", "s4")]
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
    W, label_w, mr, mt, row_h = 760, 230, 20, 30, 34
    pw = W - label_w - mr
    H = mt + row_h * len(cells) + 34
    x = lambda v: label_w + (v - lo_v) / (hi_v - lo_v) * pw
    out = [f'<svg class="forest" viewBox="0 0 {W} {H}" role="img" aria-labelledby="{name}-ft">',
           f'<title id="{name}-ft">Second-token mean of late and prefill-start binding relative to early, '
           f'with 95% confidence intervals, per setting</title>']
    t = lo_v
    while t <= hi_v + 1e-9:
        out.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{mt - 6}" y2="{H - 28}"/>')
        out.append(f'<text class="tick" x="{x(t):.1f}" y="{H - 14}" text-anchor="middle">{t * 100:+.0f}%</text>')
        t += step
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
            y = yc + (j - 0.5) * 10
            if not math.isnan(lo):
                out.append(f'<line class="ci {cls}" x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
            out.append(f'<circle class="pt {cls}" cx="{x(m):.1f}" cy="{y:.1f}" r="4.5"/>')
            tip = f"{lab} — {sname} vs early: {pct(m)}" + ("" if math.isnan(lo) else f" (95% CI {pct(lo)} to {pct(hi)})")
            x0 = x(lo) if not math.isnan(lo) else x(m) - 8
            x1 = x(hi) if not math.isnan(hi) else x(m) + 8
            out.append(f'<rect class="hit" x="{min(x0, x(m) - 8):.1f}" y="{y - 6:.1f}" '
                       f'width="{max(x1, x(m) + 8) - min(x0, x(m) - 8):.1f}" height="12" data-tip="{esc(tip)}"/>')
    out.append("</svg>")
    legend = ('<div class="legend"><span><i class="sw s2"></i>late vs early</span>'
              '<span><i class="sw s4"></i>prefill-start vs early</span>'
              '<span class="muted">dot = mean, bar = 95% CI</span></div>')
    return f'<figure class="forest-fig">{legend}{"".join(out)}</figure>'


def nice_step(raw: float) -> float:
    exp10 = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * exp10 >= raw:
            return m * exp10
    return 10 * exp10


# --- sections -----------------------------------------------------------------
def table(name: str, cell_keys: list[str], cells: list[dict]) -> str:
    extra = EXTRA.get(name, [])
    head = "".join(f"<th>{esc(LABELS.get(k, k))}</th>" for k in cell_keys)
    out = ['<div class="table-wrap"><table class="num results"><thead><tr>', head,
           '<th>Second-token mean (s)<br><span class="sub">early / late / threshold / prefill-start</span></th>',
           '<th>Late vs early<br><span class="sub">mean [95% CI]</span></th>',
           '<th>Late faster<br><span class="sub">replicates</span></th>',
           '<th>Prefill-start vs early<br><span class="sub">mean [95% CI]</span></th>',
           '<th>Prefill-start vs best of early, late<br><span class="sub">mean [95% CI]</span></th>',
           '<th>Threshold vs early<br><span class="sub">mean [95% CI]</span></th>',
           '<th>Late vs early, p99<br><span class="sub">mean [95% CI]</span></th>',
           '<th>Decision age at transfer, s<br><span class="sub">early / prefill-start</span></th>',
           '<th>Memory held before 1st token, s<br><span class="sub">early / prefill-start</span></th>',
           '<th>TTFT mean (s)</th>']
    out += [f"<th>{esc(h)}</th>" for _, h, _, _ in extra]
    out.append("<th>Verdict</th></tr></thead><tbody>")
    for d in cells:
        tds = "".join(f"<td>{esc(cell_label(k, d['cell'][k]))}</td>" for k in cell_keys)
        means = " / ".join(f"{d[f'{p}.second_mean']:.2f}" for p in POLICIES)
        row = [f"<tr>{tds}<td>{means}</td>", ci_html(d["late_vs_early"]),
               f"<td>{d['late_faster']} / {d['n_runs']}</td>",
               ci_html(d["jit_vs_early"]), ci_html(d["jit_vs_best"]), ci_html(d["thr_vs_early"]),
               ci_html(d["late_vs_early_p99"]),
               f"<td>{d['early.decision_age_mean']:.2f} / {d['jit.decision_age_mean']:.2f}</td>",
               f"<td>{d['early.mem_hold_pre_mean']:.2f} / {d['jit.mem_hold_pre_mean']:.2f}</td>",
               f"<td>{d['early.ttft_mean']:.2f}</td>"]
        row += [f"<td>{fmt(d[f'{p}.{m}'], kind)}</td>" for m, _, p, kind in extra]
        row.append(f"<td class=\"verdict\">{esc(verdict(d))}</td></tr>")
        out.append("".join(row))
    out.append("</tbody></table></div>")
    return "".join(out)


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
  {forest_svg(name, cell_keys, cells)}
  {table(name, cell_keys, cells)}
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
td.verdict { text-align: left; white-space: normal; min-width: 14ch; }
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
            m, lo, hi = d["late_vs_early"]
            jm, jlo, jhi = d["jit_vs_early"]
            bm, blo, bhi = d["jit_vs_best"]
            print(f"{exp['name']:20s} {lab:55s} late {m*100:+6.1f} [{lo*100:+6.1f},{hi*100:+6.1f}]  "
                  f"jit {jm*100:+6.1f} [{jlo*100:+6.1f},{jhi*100:+6.1f}]  jit-vs-best {bm*100:+6.1f} "
                  f"[{blo*100:+6.1f},{bhi*100:+6.1f}]  age {d['early.decision_age_mean']:.2f}")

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
      <p class="lede">{len(parts)} experiments, {total} simulation runs. Four policies in every setting:
      <b>early</b> (bind on arrival, stream KV), <b>late</b> (bind after prefill, send all KV),
      <b>threshold</b> (early iff estimated rho ≥ 1), and <b>prefill-start</b> (bind when prefill starts,
      stream KV).</p>
      {f'<ul class="summary-list">{heads}</ul>' if heads else ''}
    </header>
    <section id="method">
      <h2>Method</h2>
      <p>Metric: second-token latency (arrival to second token), the first token that needs the KV cache at
      the decode instance. Each setting is run over replicates: four disjoint windows of the trace
      (<code>workload.skip</code>, each rescaled to the same mean arrival rate), or four seeds for synthetic
      workloads. Within a replicate every policy sees the same requests and the same background traffic, so
      policies are compared <em>paired</em>: we take, per replicate, a policy's mean ÷ early's mean − 1, and
      put a 95% t interval on the average over replicates (seeds within a window are averaged first, since
      they share requests). With four replicates the t multiplier is 3.18, so intervals are conservative.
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

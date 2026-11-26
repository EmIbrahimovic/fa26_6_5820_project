"""Build an HTML report of every sweep that has results.

  python -m analysis.make_report            # writes reports/experiments.html

For each sweep in configs/sweep_*.yaml with a results/<name>/summary.csv, the
report shows: the workload actually simulated (length distributions, the
input/output ratio, arrival rate and burstiness), the cluster and network
settings with every derived bandwidth, background traffic, placement, what was
swept, and the results per policy. Everything is recomputed from the configs,
traces and summary files, so rerun it after new sweeps.
"""
from __future__ import annotations

import csv
import html
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from sim.config import ROOT, deep_merge, load_config, set_dotted
from sim.metrics import percentile
from sim.profiles import PerfModel
from sim.system import assign_roles
from sim.topology import GBPS, Topology
from sim.workload import load_requests

OUT = ROOT / "reports" / "experiments.html"
POLICIES = ["early", "late", "threshold"]

# What each sweep was for, in plain words (keyed by sweep name).
PURPOSE = {
    "smoke": "A small run to check the whole pipeline end to end before the real sweeps. "
             "It already covers the extremes of oversubscription and background load.",
    "oversub_bg": "The main sweep. It pushes the cross-rack bandwidth available to KV transfers down "
                  "(oversubscription up, background traffic up) to see whether late binding starts "
                  "to win once rho falls below 1.",
    "prefill_heavy_code": "Prefill-heavy, short-output requests from a real, bursty trace. The arrival "
                          "rate is swept because the trace's native rate barely loads the prefill instances.",
    "prefill_heavy_long": "Prefill-heavy, short-output requests with long prompts and smooth Poisson "
                          "arrivals. It is the counterpart to the Azure code sweep: same output shape, "
                          "longer prompts, no bursts.",
    "chunk_code": "Chunked prefill on the bursty Azure code trace: does splitting prompts into fixed token "
                  "budgets change TTFT, the KV production pattern, and which binding policy wins? All runs use "
                  "the fitted prefill cost so only the chunk budget differs ('whole' = no chunking).",
    "chunk_long": "Chunked prefill with long synthetic prompts (~8k tokens) and smooth arrivals at high "
                  "prefill load.",
}

TAKEAWAY = {
    "chunk_code": "Chunking raises TTFT (+7% at a 2,048 budget, +60-90% at 512) because a prefill-only node "
                  "gains nothing from it and pays ~21 ms per extra forward pass. It shifts the binding result in "
                  "both directions: at 4:1, early binding now wins (its KV is produced more slowly, so rho rises "
                  "and more of the transfer hides); at 70 req/s and 8:1, late binding's lead grows from 3% to "
                  "15-18%.",
    "chunk_long": "With a 2,048 budget the result matches whole-prompt mode (early wins at 4:1 and 8:1). At 512 "
                  "the prefill instances saturate (utilisation 0.94-0.97) and late binding narrowly wins at 8:1; "
                  "that cell is dominated by prefill queueing.",
    "smoke": "Early binding wins all four cells. The gap grows with oversubscription (about 25% at 8:1).",
    "oversub_bg": "Early binding wins every one of the 12 settings, including those where the median "
                  "rho is well below 1. Every transfer crosses the same congested rack uplinks, so late "
                  "binding's fresher choice cannot route around them, while early binding still hides "
                  "part of each transfer behind prefill.",
    "prefill_heavy_code": "The only sweep where late binding beats early. At 70 req/s and 8:1 it wins clearly "
                          "(mean 8.21 s vs 9.21 s, p99 20.2 s vs 25.0 s). At 40 req/s and 4:1 it is narrowly "
                          "ahead on the mean (3.40 s vs 3.42 s), and at 40 req/s late and threshold have a "
                          "lower p99 than early at both 4:1 and 8:1. These are the high-load runs, where the "
                          "trace's bursts make early binding choose a decode instance seconds before the KV moves.",
    "prefill_heavy_long": "Early binding wins all 9 settings, even at rho around 0.16. The output shape "
                          "matches the Azure code sweep but arrivals are smooth Poisson, so short outputs alone "
                          "do not make late binding win. Burstiness probably matters, but it is not the whole "
                          "story: the Mooncake sweeps are bursty too (groups of ~17 requests every ~3 s) and "
                          "early binding still won there, at lower load.",
}

LABELS = {
    "network.oversubscription": "Oversubscription",
    "background.load": "Background load",
    "workload.target_rps": "Arrival rate (req/s)",
    "workload.rate": "Arrival rate (req/s)",
    "router.policy": "Binding policy",
    "router.staleness_s": "Router staleness (s)",
    "background.duty_cycle": "Background duty cycle",
    "network.kv_flow_max_gbps": "Per-transfer cap (Gb/s)",
    "instances.prefill_chunk_tokens": "Prefill chunk budget (tokens)",
    "workload.path": "Trace",
}

TRACE_NAMES = {
    "mooncake_arxiv.jsonl": "Mooncake arxiv trace (FAST '25 release)",
    "mooncake_conversation.jsonl": "Mooncake conversation trace (FAST '25 release)",
    "azure_code_2023.csv": "Azure LLM inference trace 2023, code",
    "azure_conv_2023.csv": "Azure LLM inference trace 2023, conversation",
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def esc(x) -> str:
    return html.escape(str(x))


def fmt_num(v, digits=3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, float):
        if v == int(v) and abs(v) < 1e6:
            return f"{int(v):,}"
        if abs(v) >= 100:
            return f"{v:,.0f}"
        return f"{v:.{digits}g}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def gbps(bytes_per_s: float) -> str:
    g = bytes_per_s / GBPS
    if g >= 1000:
        return f"{g / 1000:g} Tb/s"
    return f"{g:g} Gb/s"


def as_value(s: str):
    try:
        f = float(s)
        return int(f) if f == int(f) else f
    except ValueError:
        return s


def value_label(key: str, v) -> str:
    if key == "network.oversubscription":
        return f"{fmt_num(float(v))}:1"
    if key == "background.load":
        return f"{float(v) * 100:.0f}%"
    if key == "instances.prefill_chunk_tokens":
        return "whole" if v in (None, "", "None") else f"{fmt_num(float(v))}"
    if key == "workload.path":
        return TRACE_NAMES.get(Path(str(v)).name, str(v))
    return fmt_num(v if not isinstance(v, (int, float)) else float(v))


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_sweeps():
    sweeps = []
    for path in sorted((ROOT / "configs").glob("sweep_*.yaml")):
        sw = yaml.safe_load(path.read_text())
        res = ROOT / "results" / sw["name"] / "summary.csv"
        sw["_config_path"] = path.relative_to(ROOT).as_posix()
        sw["_has_results"] = res.exists()
        if res.exists():
            with open(res) as fh:
                sw["_rows"] = list(csv.DictReader(fh))
            sw["_mtime"] = res.stat().st_mtime
        sweeps.append(sw)
    order = ["smoke", "oversub_bg", "prefill_heavy_code", "prefill_heavy_long", "chunk_code", "chunk_long"]
    sweeps.sort(key=lambda s: (not s["_has_results"], order.index(s["name"]) if s["name"] in order else 99))
    return sweeps


def cfg_for(sweep: dict, point: dict | None = None) -> dict:
    over: dict = {}
    for k, v in (point or {}).items():
        set_dotted(over, k, v)
    return load_config(overrides=deep_merge(sweep.get("base", {}), over))


def workload_stats(cfg: dict, cap_tokens: int) -> dict:
    reqs = load_requests(cfg, ROOT, cap_tokens)
    inp = [r.prompt_tokens for r in reqs]
    out = [r.output_tokens for r in reqs]
    ratio = [i / o for i, o in zip(inp, out)]
    arr = [r.arrival for r in reqs]
    gaps = [b - a for a, b in zip(arr, arr[1:])]
    span = arr[-1] - arr[0]
    rate = (len(arr) - 1) / span if span > 0 else math.nan
    per_s = Counter(int(t) for t in arr)
    mean_gap = statistics.fmean(gaps) if gaps else math.nan
    cv = statistics.pstdev(gaps) / mean_gap if gaps and mean_gap > 0 else math.nan
    uniq = sorted(set(arr))
    ugaps = [b - a for a, b in zip(uniq, uniq[1:])]
    return {
        "n": len(reqs), "input": inp, "output": out, "ratio": ratio,
        "tick": statistics.median(ugaps) if ugaps else math.nan, "per_tick": len(arr) / len(uniq),
        "max_per_tick": max(Counter(arr).values()),
        "rate": rate, "span": span, "peak_per_s": max(per_s.values()),
        "cv": cv, "same_time": sum(1 for g in gaps if g == 0) / max(len(gaps), 1),
    }


def full_trace_stats(cfg: dict, cap_tokens: int) -> dict | None:
    if cfg["workload"]["kind"] == "synthetic":
        return None
    c = json.loads(json.dumps(cfg))
    c["workload"]["max_requests"] = None
    c["workload"]["target_rps"] = None
    c["workload"]["rate_scale"] = 1.0
    return workload_stats(c, cap_tokens)


def dist_summary(xs):
    return {"mean": statistics.fmean(xs), "p10": percentile(xs, 10), "p50": percentile(xs, 50),
            "p90": percentile(xs, 90), "p99": percentile(xs, 99), "min": min(xs), "max": max(xs)}


# --------------------------------------------------------------------------
# SVG charts
# --------------------------------------------------------------------------
def histogram_svg(xs, title: str, unit: str, chart_id: str) -> str:
    """Histogram with log2-spaced bins; share of requests on the y axis."""
    lo = math.floor(math.log2(min(xs)))
    hi = math.ceil(math.log2(max(xs)))
    if hi == lo:
        hi = lo + 1
    # half-octave bins
    edges = [2 ** (lo + k / 2) for k in range(int((hi - lo) * 2) + 1)]
    counts = [0] * (len(edges) - 1)
    for x in xs:
        i = min(int((math.log2(x) - lo) * 2), len(counts) - 1)
        counts[i] += 1
    n = len(xs)
    shares = [c / n for c in counts]
    W, H = 360, 168
    ml, mr, mt, mb = 40, 10, 12, 34
    pw, ph = W - ml - mr, H - mt - mb
    ymax = max(shares)
    # nice y max
    step = 0.05 if ymax <= 0.3 else 0.1 if ymax <= 0.6 else 0.25
    ytop = math.ceil(ymax / step) * step
    nb = len(counts)
    bw = pw / nb
    parts = [f'<svg class="hist" viewBox="0 0 {W} {H}" role="img" aria-labelledby="{chart_id}-t">',
             f'<title id="{chart_id}-t">{esc(title)}: share of requests per half-octave bin</title>']
    # grid + y labels
    k = 0
    while k * step <= ytop + 1e-9:
        v = k * step
        y = mt + ph - v / ytop * ph
        parts.append(f'<line class="grid" x1="{ml}" x2="{W - mr}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{ml - 6}" y="{y + 3.5:.1f}" text-anchor="end">{v * 100:.0f}%</text>')
        k += 1
    # bars
    for i, s in enumerate(shares):
        x = ml + i * bw
        h = s / ytop * ph
        a, b = edges[i], edges[i + 1]
        tip = f"{fmt_num(round(a, 2))}–{fmt_num(round(b, 2))} {unit}: {counts[i]:,} requests ({s * 100:.1f}%)"
        parts.append(f'<rect class="hit" x="{x:.1f}" y="{mt}" width="{bw:.1f}" height="{ph}" data-tip="{esc(tip)}"/>')
        if h > 0:
            hh = max(h, 1.5)
            parts.append(f'<path class="bar" d="{bar_path(x + 1, mt + ph - hh, bw - 2, hh)}"/>')
    # baseline + x labels at whole octaves (thinned)
    parts.append(f'<line class="axis" x1="{ml}" x2="{W - mr}" y1="{mt + ph}" y2="{mt + ph}"/>')
    octs = list(range(lo, hi + 1))
    every = max(1, math.ceil(len(octs) / 7))
    for j, e in enumerate(octs):
        if j % every:
            continue
        x = ml + (e - lo) * 2 * bw
        v = 2 ** e
        lab = f"{v / 1000:g}k" if v >= 1000 else (f"{v:g}" if v >= 1 else f"1/{1 / v:g}")
        parts.append(f'<line class="axis" x1="{x:.1f}" x2="{x:.1f}" y1="{mt + ph}" y2="{mt + ph + 4}"/>')
        parts.append(f'<text class="tick" x="{x:.1f}" y="{mt + ph + 16}" text-anchor="middle">{lab}</text>')
    parts.append(f'<text class="axis-label" x="{ml + pw / 2}" y="{H - 3}" text-anchor="middle">{esc(unit)} (log scale)</text>')
    parts.append("</svg>")
    return "".join(parts)


def bar_path(x, y, w, h, r=3):
    """Bar with rounded top corners, square at the baseline."""
    r = min(r, w / 2, h)
    return (f"M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
            f"H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z")


def policy_lines_svg(rows, x_key, panel_keys, metric, chart_id) -> str:
    """Small multiples: metric vs x for each policy, one panel per value of the other keys."""
    panels = defaultdict(list)
    for r in rows:
        panels[tuple(r[k] for k in panel_keys)].append(r)
    keys = sorted(panels, key=lambda t: tuple(float(v) if _isnum(v) else 0 for v in t))
    xs_all = sorted({float(r[x_key]) for r in rows})
    ymax = max(float(r[metric]) for r in rows)
    ytop = nice_top(ymax)
    W, H = 250, 180
    ml, mr, mt, mb = 38, 12, 26, 34
    pw, ph = W - ml - mr, H - mt - mb
    out = ['<div class="multiples">']
    for pk in keys:
        pr = panels[pk]
        name = ", ".join(f"{LABELS.get(k, k)} {value_label(k, as_value(v))}" for k, v in zip(panel_keys, pk)) or "All runs"
        svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(name)}">']
        svg.append(f'<text class="panel-title" x="{ml}" y="14">{esc(name)}</text>')
        for v in nice_ticks(ytop):
            y = mt + ph - v / ytop * ph
            svg.append(f'<line class="grid" x1="{ml}" x2="{W - mr}" y1="{y:.1f}" y2="{y:.1f}"/>')
            svg.append(f'<text class="tick" x="{ml - 6}" y="{y + 3.5:.1f}" text-anchor="end">{v:g}</text>')

        def xpos(x):
            i = xs_all.index(x)
            return ml + (i / max(len(xs_all) - 1, 1)) * pw

        svg.append(f'<line class="axis" x1="{ml}" x2="{W - mr}" y1="{mt + ph}" y2="{mt + ph}"/>')
        for x in xs_all:
            svg.append(f'<text class="tick" x="{xpos(x):.1f}" y="{mt + ph + 15}" text-anchor="middle">'
                       f'{esc(value_label(x_key, x))}</text>')
        for pi, pol in enumerate(POLICIES):
            pts = sorted((float(r[x_key]), float(r[metric])) for r in pr if r["router.policy"] == pol)
            if not pts:
                continue
            d = " ".join(f"{'M' if i == 0 else 'L'}{xpos(x):.1f},{mt + ph - y / ytop * ph:.1f}" for i, (x, y) in enumerate(pts))
            svg.append(f'<path class="line s{pi + 1}" d="{d}"/>')
            for x, y in pts:
                cx, cy = xpos(x), mt + ph - y / ytop * ph
                tip = f"{pol}, {value_label(x_key, x)}: {y:.3g} s"
                svg.append(f'<circle class="dot s{pi + 1}" cx="{cx:.1f}" cy="{cy:.1f}" r="4"/>')
                svg.append(f'<circle class="hit" cx="{cx:.1f}" cy="{cy:.1f}" r="10" data-tip="{esc(tip)}"/>')
        svg.append(f'<text class="axis-label" x="{ml + pw / 2}" y="{H - 3}" text-anchor="middle">'
                   f'{esc(LABELS.get(x_key, x_key))}</text>')
        svg.append("</svg>")
        out.append("".join(svg))
    out.append("</div>")
    return "".join(out)


def _isnum(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def nice_top(v):
    if v <= 0:
        return 1
    mag = 10 ** math.floor(math.log10(v))
    for m in (1, 2, 2.5, 5, 10):
        if v <= m * mag:
            return m * mag
    return 10 * mag


def nice_ticks(top):
    step = top / 4
    return [step * i for i in range(5)]


# --------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------
def network_rows(cfg: dict, oversubs) -> str:
    rows = []
    for o in oversubs:
        c = json.loads(json.dumps(cfg))
        c["network"]["oversubscription"] = o
        t = Topology(c)
        inst = t.up[0].capacity
        rack_inst_total = inst * t.ips * t.spr
        eff = rack_inst_total / t.rack_uplink_total
        rows.append(
            f"<tr><td>{fmt_num(float(o))}:1</td><td>{gbps(inst)}</td>"
            f"<td>{gbps(inst * t.ips)}</td>"
            f"<td>{gbps(c['network']['nics_per_server'] * c['network']['nic_gbps'] * GBPS)}</td>"
            f"<td>{gbps(t.l2s[0][0].capacity)}</td><td>{gbps(t.rack_uplink_total)}</td>"
            f"<td>{eff:g}:1</td></tr>")
    return "".join(rows)


def placement_svg(cfg: dict) -> str:
    topo = Topology(cfg)
    roles = assign_roles(topo, cfg["cluster"]["pd_ratio"], cfg["cluster"]["placement"])
    W = 640
    rack_w = (W - 20) / topo.n_racks
    H = 196
    parts = [f'<svg class="topo" viewBox="0 0 {W} {H}" role="img" aria-label="Rack layout of prefill and decode instances">']
    sp_y, leaf_y, srv_y = 22, 84, 120
    spine_x = [W / 2 + (k - (topo.n_spines - 1) / 2) * 110 for k in range(topo.n_spines)]
    leaf_x = [10 + rack_w * (r + 0.5) for r in range(topo.n_racks)]
    for lx in leaf_x:
        for sx in spine_x:
            parts.append(f'<line class="link" x1="{lx:.1f}" y1="{leaf_y - 10}" x2="{sx:.1f}" y2="{sp_y + 10}"/>')
    for k, sx in enumerate(spine_x):
        parts.append(f'<rect class="switch" x="{sx - 34:.1f}" y="{sp_y - 10}" width="68" height="20" rx="4"/>')
        parts.append(f'<text class="node-label" x="{sx:.1f}" y="{sp_y + 4}" text-anchor="middle">spine {k}</text>')
    for r, lx in enumerate(leaf_x):
        parts.append(f'<rect class="switch" x="{lx - 34:.1f}" y="{leaf_y - 10}" width="68" height="20" rx="4"/>')
        parts.append(f'<text class="node-label" x="{lx:.1f}" y="{leaf_y + 4}" text-anchor="middle">leaf {r}</text>')
        x0 = 10 + rack_w * r + 8
        sw = (rack_w - 16) / topo.spr
        for s in range(topo.spr):
            server = r * topo.spr + s
            sx = x0 + s * sw
            parts.append(f'<line class="link" x1="{lx:.1f}" y1="{leaf_y + 10}" x2="{sx + sw / 2 - 1:.1f}" y2="{srv_y}"/>')
            parts.append(f'<rect class="server" x="{sx:.1f}" y="{srv_y}" width="{sw - 4:.1f}" height="54" rx="4"/>')
            for j in range(topo.ips):
                inst = server * topo.ips + j
                role = roles[inst]
                iy = srv_y + 5 + j * 24
                parts.append(f'<rect class="inst {role}" x="{sx + 4:.1f}" y="{iy}" width="{sw - 12:.1f}" height="20" rx="3"/>')
                parts.append(f'<text class="inst-label" x="{sx + sw / 2 - 2:.1f}" y="{iy + 14}" text-anchor="middle">'
                             f'{"P" if role == "prefill" else "D"}{inst}</text>')
        parts.append(f'<text class="tick" x="{lx:.1f}" y="{H - 6}" text-anchor="middle">rack {r}</text>')
    parts.append("</svg>")
    return "".join(parts)


def stats_table(stats: dict, full: dict | None) -> str:
    def row(name, xs, unit):
        d = dist_summary(xs)
        return (f"<tr><th scope=\"row\">{name}</th>" + "".join(
            f"<td>{fmt_num(round(d[k], 2) if k in ('mean',) or d[k] < 10 else d[k])}</td>"
            for k in ("mean", "p10", "p50", "p90", "p99", "max")) + f"<td class=\"muted\">{unit}</td></tr>")
    body = row("Input (prompt)", stats["input"], "tokens") + row("Output", stats["output"], "tokens") + \
        row("Input ÷ output", stats["ratio"], "ratio")
    out = ('<div class="table-wrap"><table class="num"><thead><tr><th></th><th>Mean</th><th>p10</th><th>p50</th>'
           '<th>p90</th><th>p99</th><th>Max</th><th></th></tr></thead><tbody>' + body + "</tbody></table></div>")
    if full:
        fi, fo = dist_summary(full["input"]), dist_summary(full["output"])
        fr = sum(full["input"]) / sum(full["output"])
        out += (f'<p class="note">The simulated requests are a slice of the full trace '
                f'({full["n"]:,} requests over {full["span"] / 60:.0f} min at {full["rate"]:.2f} req/s). '
                f'Full trace: median input {fmt_num(fi["p50"])}, mean {fmt_num(round(fi["mean"]))} tokens; '
                f'median output {fmt_num(fo["p50"])}, mean {fmt_num(round(fo["mean"]))} tokens; '
                f'total input ÷ total output {fr:.1f}.</p>')
    return out


def results_table(rows, keys) -> str:
    grid = defaultdict(dict)
    for r in rows:
        grid[tuple(r[k] for k in keys)][r["router.policy"]] = r
    pts = sorted(grid, key=lambda t: tuple(float(v) if _isnum(v) else 0 for v in t))
    head = "".join(f"<th>{esc(LABELS.get(k, k))}</th>" for k in keys)
    out = ['<div class="table-wrap"><table class="num results"><thead><tr>', head,
           '<th>Early<br><span class="sub">mean / p99</span></th>',
           '<th>Late<br><span class="sub">mean / p99</span></th>',
           '<th>Threshold<br><span class="sub">mean / p99</span></th>',
           '<th>Early vs late<br><span class="sub">mean</span></th>',
           '<th>Median rho<br><span class="sub">early / late</span></th>',
           '<th>Threshold bound early</th>',
           '<th>Exposed transfer<br><span class="sub">early / late, mean s</span></th>',
           '<th>TTFT mean (s)</th>',
           '<th>Background carried</th>',
           '</tr></thead><tbody>']
    for pt in pts:
        c = grid[pt]
        means = {p: float(c[p]["second_mean"]) for p in POLICIES if p in c}
        p99s = {p: float(c[p]["second_p99"]) for p in POLICIES if p in c}
        best_m = min(means, key=means.get)
        best_p = min(p99s, key=p99s.get)
        cells = []
        for p in POLICIES:
            if p not in c:
                cells.append("<td>–</td>")
                continue
            m = f'<b>{means[p]:.3f}</b>' if p == best_m else f"{means[p]:.3f}"
            q = f'<b>{p99s[p]:.2f}</b>' if p == best_p else f"{p99s[p]:.2f}"
            cls = ' class="win"' if p == best_m else ""
            cells.append(f"<td{cls}>{m} / {q}</td>")
        gap = (means["late"] - means["early"]) / means["late"] * 100 if "early" in c and "late" in c else math.nan
        gap_txt = (f'<span class="pill {"early" if gap > 0 else "late"}">'
                   f'{"early" if gap > 0 else "late"} {abs(gap):.1f}% better</span>')
        rho = f'{float(c["early"]["rho_est_median"]):.2f} / {float(c["late"]["rho_est_median"]):.2f}'
        fe = f'{float(c["threshold"]["frac_early"]) * 100:.0f}%' if "threshold" in c else "–"
        exp = f'{float(c["early"]["exposed_mean"]):.3f} / {float(c["late"]["exposed_mean"]):.3f}'
        ttft = f'{float(c["late"]["ttft_mean"]):.3f}'
        bg = statistics.fmean(float(c[p]["bg_carried_load"]) for p in c) * 100
        vals = "".join(f"<td>{esc(value_label(k, as_value(v)))}</td>" for k, v in zip(keys, pt))
        out.append(f"<tr>{vals}{''.join(cells)}<td>{gap_txt}</td><td>{rho}</td><td>{fe}</td>"
                   f"<td>{exp}</td><td>{ttft}</td><td>{bg:.0f}%</td></tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def settings_list(items) -> str:
    out = ['<dl class="settings">']
    for label, value, how, varied in items:
        cls = ' class="varied"' if varied else ""
        tag = ' <span class="tag">swept</span>' if varied else ""
        out.append(f'<div{cls}><dt>{esc(label)}{tag}</dt>'
                   f'<dd><span class="val">{value}</span>'
                   + (f'<span class="how">{how}</span>' if how else "") + "</dd></div>")
    out.append("</dl>")
    return "".join(out)


def experiment_section(sw: dict, perf: PerfModel) -> str:
    name = sw["name"]
    grid = sw.get("grid", {})
    varied = [k for k in grid if k != "router.policy"]
    cfg = cfg_for(sw)
    cap_tokens = int(float(cfg["instances"]["decode_kv_capacity_gb"]) * 1e9 / cfg["model"]["kv_bytes_per_token"])
    w = cfg["workload"]
    rows = sw["_rows"]
    n_runs = len(rows)

    # workload: lengths do not depend on rate, so one stats pass is enough
    stats = workload_stats(cfg, cap_tokens)
    full = full_trace_stats(cfg, cap_tokens)
    rate_key = next((k for k in varied if k in ("workload.target_rps", "workload.rate")), None)
    rates = []
    for v in (grid[rate_key] if rate_key else [None]):
        c = cfg_for(sw, {rate_key: v} if rate_key else None)
        st = workload_stats(c, cap_tokens)
        rates.append((v, st))

    if w["kind"] == "synthetic":
        trace_desc = (f"Synthetic: Poisson arrivals; prompt lengths log-normal with median "
                      f"≈{w['prompt_tokens']:,} tokens (σ = {w['prompt_sigma']} in log space); every request "
                      f"has {w['output_tokens']} output tokens.")
        source = "generated (seed 1)"
    else:
        tname = TRACE_NAMES.get(Path(w["path"]).name, w["path"])
        trace_desc = f"{tname}. First {stats['n']:,} requests of the trace, in arrival order."
        source = f"<code>{esc(w['path'])}</code>"

    # arrival table
    arr_rows = []
    for v, st in rates:
        label = f"{fmt_num(float(v))} req/s target" if v is not None else (
            "trace's own timing" if w["kind"] != "synthetic" else "")
        arr_rows.append(f"<tr><td>{esc(label)}</td><td>{st['rate']:.2f}</td><td>{st['span']:.0f}</td>"
                        f"<td>{st['peak_per_s']}</td><td>{st['peak_per_s'] / st['rate']:.1f}×</td>"
                        f"<td>{st['cv']:.2f}</td><td>{st['same_time'] * 100:.0f}%</td></tr>")
    arrival_html = ('<div class="table-wrap"><table class="num"><thead><tr><th>Setting</th><th>Mean rate (req/s)</th>'
                    '<th>Span (s)</th><th>Busiest second</th><th>Peak ÷ mean</th><th>Gap CV</th>'
                    '<th>Same-timestamp arrivals</th></tr></thead><tbody>' + "".join(arr_rows) +
                    '</tbody></table></div><p class="note">Gap CV is the coefficient of variation of the time '
                    'between consecutive arrivals: 1 for Poisson arrivals, higher for burstier traffic. '
                    'Rescaling a trace to a target rate keeps its burst shape.</p>')
    if stats["same_time"] > 0.5:
        native = rates[0][1]
        arrival_html += (f'<p class="warn"><b>Timestamps are quantised.</b> In this trace, requests arrive in groups that '
                         f'share one timestamp: on average {native["per_tick"]:.1f} requests (up to '
                         f'{native["max_per_tick"]}) every {native["tick"]:.2f} s. The simulator releases each group '
                         f'at the same instant, so arrivals are much burstier than the mean rate suggests.</p>')

    # network
    n = cfg["network"]
    oversubs = grid.get("network.oversubscription", [n["oversubscription"]])
    topo = Topology(cfg)
    inst_bw = topo.up[0].capacity
    kv_rate_med = perf.kv_bytes(int(percentile(stats["input"], 50))) / perf.prefill_time(int(percentile(stats["input"], 50)))
    net_html = (
        '<div class="table-wrap"><table class="num"><thead><tr><th>Oversubscription</th>'
        '<th>GPU instance ↔ leaf<br><span class="sub">per instance, each way</span></th>'
        '<th>Server ↔ leaf<br><span class="sub">2 instances</span></th>'
        '<th>Fabric sizing<br><span class="sub">NIC per server</span></th>'
        '<th>Leaf ↔ spine<br><span class="sub">per link</span></th>'
        '<th>Uplinks<br><span class="sub">per rack</span></th>'
        '<th>Effective<br><span class="sub">oversub.</span></th>'
        '</tr></thead><tbody>' + network_rows(cfg, oversubs) + '</tbody></table></div>'
        '<p class="note">All links are full duplex; capacities are per direction. Effective oversubscription = '
        'total instance-link capacity in a rack (8 × the instance link) ÷ that rack\'s uplinks. It is 2× the nominal '
        'value here because the fabric is sized for one NIC per server while each of the two instances on a '
        'server has its own link.</p>')
    flow_cap = n.get("kv_flow_max_gbps")

    # background
    b = cfg["background"]
    loads = grid.get("background.load", [b["load"]])
    duties = grid.get("background.duty_cycle", [b["duty_cycle"]])
    carried = defaultdict(list)
    for r in rows:
        carried[as_value(r.get("background.load", b["load"]))].append(float(r["bg_carried_load"]))
    carried_txt = ", ".join(f"{value_label('background.load', k)} configured → {statistics.fmean(v) * 100:.0f}% carried"
                            for k, v in sorted(carried.items(), key=lambda kv: float(kv[0])))

    roles = assign_roles(topo, cfg["cluster"]["pd_ratio"], cfg["cluster"]["placement"])
    n_p = roles.count("prefill")
    n_d = roles.count("decode")
    frac_cross = statistics.fmean(float(r["frac_cross"]) for r in rows)

    rt = cfg["router"]
    settings = [
        ("Trace", esc(trace_desc), f"Source: {source}.", "workload.path" in varied),
        ("Requests simulated", f"{stats['n']:,} per run", "Requests whose prompt + output would not fit in one "
         f"decode instance's KV memory ({cap_tokens:,} tokens) are dropped; output is clamped to at least 2 tokens.", False),
        ("Arrival rate", ", ".join(f"{st['rate']:.2f}" for _, st in rates) + " req/s",
         ("Swept with <code>workload.target_rps</code>: the trace's timestamps are rescaled so the mean rate hits the target."
          if rate_key == "workload.target_rps" else
          "Swept with <code>workload.rate</code>: the Poisson rate of the generator." if rate_key == "workload.rate" else
          "The trace's own timestamps, unscaled (<code>rate_scale: 1</code>)."), rate_key is not None),
        ("Oversubscription", ", ".join(f"{fmt_num(float(o))}:1" for o in oversubs),
         "Leaf downlink capacity ÷ leaf uplink capacity, where the downlink side is "
         "<code>servers_per_rack × nics_per_server × nic_gbps</code>.", "network.oversubscription" in varied),
        ("NICs per server", f"{n['nics_per_server']} × {n['nic_gbps']} Gb/s",
         "Used only to size the leaf–spine fabric. Real H100 servers have 8 (one per GPU); 1 models KV traffic "
         "on a frontend-style network.", False),
        ("NICs per KV transfer", f"{n['kv_nics_per_instance']} per instance ({gbps(inst_bw)})",
         "Each model instance (4 GPUs, tensor-parallel 4) has its own up and down link to the leaf of this capacity.", False),
        ("Per-transfer cap", f"{flow_cap} Gb/s" if flow_cap else "none",
         "Optional software limit on a single KV transfer.", "network.kv_flow_max_gbps" in varied),
        ("Background traffic", ", ".join(value_label("background.load", l) for l in loads) +
         " of leaf uplink capacity; " + ("steady" if all(float(d) >= 1 for d in duties) else
                                         "duty cycles " + ", ".join(str(d) for d in duties)),
         f"{b['sources_per_rack']} sources per rack, each sending to a random other rack, spread over all "
         f"{n['n_spines']} spines and re-pointed every ~{b['period_s'] * 1000:.0f} ms on average. Rate-limited, "
         f"only on leaf–spine links (never on instance NICs). Measured: {carried_txt}.",
         "background.load" in varied or "background.duty_cycle" in varied),
        ("Prefill : decode", f"{cfg['cluster']['pd_ratio'][0]}:{cfg['cluster']['pd_ratio'][1]} "
         f"({n_p} prefill, {n_d} decode instances)", "32 instances: 16 servers × 2 instances (TP = 4 on 8 H100s).", False),
        ("Placement", f"<code>{esc(cfg['cluster']['placement'])}</code>: "
         f"{frac_cross * 100:.0f}% of KV transfers crossed racks",
         "Prefill instances fill servers 0–7 (racks 0–1), decode instances servers 8–15 (racks 2–3), so every "
         "transfer goes instance NIC → leaf → spine → leaf → instance NIC." if cfg["cluster"]["placement"] == "by_server"
         else "", False),
        ("Prefill scheduling",
         (f"chunked, budgets {', '.join(value_label('instances.prefill_chunk_tokens', v) for v in grid['instances.prefill_chunk_tokens'])} tokens per step"
          if "instances.prefill_chunk_tokens" in grid else
          f"whole prompts, batched up to {cfg['instances']['prefill_max_batch_tokens']:,} tokens"),
         ("Cost: " + ("smooth fit of the timing table (about 21 ms per forward pass + per-token + attention)"
                      if cfg["profile"].get("prefill_model") == "fit" or "instances.prefill_chunk_tokens" in grid
                      else "measured timing table, interpolated") + "."),
         "instances.prefill_chunk_tokens" in varied),
        ("Router", f"snapshot every {rt['staleness_s'] * 1000:g} ms; decode choice: <code>{esc(rt['decode_select'])}</code>",
         f"Scores each decode instance by estimated exposed transfer time + decode step time, plus "
         f"{rt['mem_wait_penalty_s']} s if it lacks free KV memory. Threshold policy binds early iff "
         f"estimated rho ≥ {rt['threshold']}.", "router.staleness_s" in varied),
        ("Policies", "early, late, threshold", "Each grid point is run once per policy with identical requests.", True),
    ]

    # charts
    hists = (f'<div class="hists">'
             f'<figure>{histogram_svg(stats["input"], "Input length", "tokens", name + "-in")}'
             f'<figcaption>Input (prompt) length</figcaption></figure>'
             f'<figure>{histogram_svg(stats["output"], "Output length", "tokens", name + "-out")}'
             f'<figcaption>Output length</figcaption></figure>'
             f'<figure>{histogram_svg(stats["ratio"], "Input-output ratio", "input ÷ output", name + "-ratio")}'
             f'<figcaption>Input ÷ output per request</figcaption></figure></div>')

    x_key = varied[0] if varied else None
    panel_keys = varied[1:]
    lines = policy_lines_svg(rows, x_key, panel_keys, "second_mean", name + "-lines") if x_key else ""
    when = __import__("datetime").datetime.fromtimestamp(sw["_mtime"]).strftime("%b %d, %Y")

    return f"""
<section class="exp" id="{esc(name)}">
  <header class="exp-head">
    <p class="eyebrow">Sweep <code>{esc(name)}</code> · {n_runs} runs · results from {when}</p>
    <h2>{esc(TITLES.get(name, name))}</h2>
    <p class="lede">{esc(PURPOSE.get(name, ""))}</p>
    <p class="swept">Swept: {", ".join(f"<b>{esc(LABELS.get(k, k))}</b> ({', '.join(esc(value_label(k, v)) for v in grid[k])})" for k in grid)}.
    Config: <code>{esc(sw["_config_path"])}</code>.</p>
  </header>

  <div class="takeaway"><h3>Result</h3><p>{esc(TAKEAWAY.get(name, ""))}</p></div>

  <h3>Setup</h3>
  {settings_list(settings)}

  <h3>Workload</h3>
  {hists}
  {stats_table(stats, full)}
  <h4>Arrivals</h4>
  {arrival_html}
  <p class="note">At the median prompt ({fmt_num(percentile(stats["input"], 50))} tokens) prefill produces KV at
  {kv_rate_med * 8 / 1e9:.1f} Gb/s, so a single transfer has rho ≈ {inst_bw / kv_rate_med:.0f} on an idle {gbps(inst_bw)} instance link.
  rho only drops below 1 when shared links are congested.</p>

  <h3>Network</h3>
  {net_html}

  <h3>Results: second-token latency</h3>
  <p class="note">Seconds from arrival to the second output token, the first token that needs the KV cache at the
  decode instance. Bold = lowest of the three policies; the highlighted cell has the lowest mean.</p>
  {results_table(rows, varied)}
  <div class="legend" aria-hidden="true"><span><i class="sw s1"></i>early</span><span><i class="sw s2"></i>late</span><span><i class="sw s3"></i>threshold</span></div>
  {lines}
</section>"""


TITLES = {
    "chunk_code": "Chunked prefill: Azure code trace",
    "chunk_long": "Chunked prefill: long synthetic prompts",
    "smoke": "Smoke test",
    "oversub_bg": "Oversubscription × background load",
    "prefill_heavy_code": "Prefill-heavy: Azure code trace",
    "prefill_heavy_long": "Prefill-heavy: long synthetic prompts",
}


def common_section(cfg: dict, perf: PerfModel) -> str:
    m = cfg["model"]
    i = cfg["instances"]
    kv_rows = "".join(
        f"<tr><td>{p:,}</td><td>{perf.prefill_time(p):.3f}</td><td>{perf.kv_bytes(p) / 1e9:.2f}</td>"
        f"<td>{perf.kv_bytes(p) / perf.prefill_time(p) * 8 / 1e9:.1f}</td></tr>"
        for p in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072))
    return f"""
<section id="common">
  <h2>Shared by every experiment</h2>
  <p class="lede">These settings never changed between sweeps. Each experiment below lists only what it set or varied on top.</p>
  <div class="cols">
    <div>
      {settings_list([
        ("Cluster", "128 H100s: 16 servers × 8 GPUs, 4 servers per rack, 4 racks, 4 spines", "", False),
        ("Model", f"{esc(m['name'])}, {m['n_layers']} layers, KV {m['kv_bytes_per_token'] / 1024:.0f} KB per token",
         "80 layers × 8 KV heads × 128 dims × 2 (K and V) × 2 bytes.", False),
        ("Instance", "Tensor-parallel 4, so 2 instances per server", "", False),
        ("Timing data", "SplitwiseSim measurements, Llama-2-70B on H100, TP = 4",
         "Same KV layout as Llama-3.1-70B. Prefill above 8k tokens is extrapolated with a quadratic fit.", False),
        ("Prefill batching", f"up to {i['prefill_max_batch_tokens']:,} tokens per batch", "", False),
        ("Decode memory", f"{i['decode_kv_capacity_gb']} GB of KV per instance, batch ≤ {i['decode_max_batch']}",
         "Memory for prompt + output is reserved before KV moves; early binding reserves it on arrival.", False),
        ("Intra-server link", f"{cfg['network']['nvlink_GBps']} GB/s NVLink", "Unused here: placement keeps prefill and decode on different servers.", False),
        ("Seed", str(cfg.get("seed")), "Same requests and background traffic for every policy at a grid point.", False),
      ])}
    </div>
    <div>
      <h4>How fast prefill produces KV</h4>
      <div class="table-wrap"><table class="num"><thead><tr><th>Prompt (tokens)</th><th>Prefill (s)</th><th>KV (GB)</th>
      <th>KV rate (Gb/s)</th></tr></thead><tbody>{kv_rows}</tbody></table></div>
      <p class="note">rho = bandwidth a transfer gets ÷ this rate. Prefill is super-linear in prompt length, so long prompts produce KV more slowly.</p>
    </div>
  </div>
  <figure class="topo-fig">{placement_svg(cfg)}
    <figcaption><span class="key prefill"></span>prefill <span class="key decode"></span>decode.
    Placement <code>by_server</code> with P:D 1:1, used by every experiment so far: prefill in racks 0–1,
    decode in racks 2–3, every leaf connected to every spine.</figcaption></figure>
</section>"""


def metrics_section() -> str:
    return """
<section id="terms">
  <h2>How to read the results</h2>
  <dl class="terms">
    <div><dt>Early binding</dt><dd>Pick the decode instance on arrival and stream each layer's KV as soon as prefill computes it.</dd></div>
    <div><dt>Late binding</dt><dd>Pick the decode instance after prefill, with fresher information, then send the whole KV cache.</dd></div>
    <div><dt>Threshold</dt><dd>On arrival, estimate rho for the best candidate; bind early if it is at least 1, otherwise wait and bind late.</dd></div>
    <div><dt>rho</dt><dd>Router's estimate, at bind time, of the bandwidth the transfer will get ÷ the rate prefill produces KV. "Median rho" is over requests in a run.</dd></div>
    <div><dt>TTFT</dt><dd>Arrival → first token. It comes from prefill, so it does not depend on the binding policy.</dd></div>
    <div><dt>Second-token latency</dt><dd>Arrival → second token. Needs the full KV at the decode instance plus one decode step, so the binding policy shows up here.</dd></div>
    <div><dt>Exposed transfer</dt><dd>How long after the first token the KV finished arriving: the transfer time the user actually waited for.</dd></div>
    <div><dt>Background carried</dt><dd>Background bytes actually delivered ÷ total leaf-uplink capacity over the run. Can be below the configured load where bursts collide.</dd></div>
  </dl>
</section>"""


def not_run_section(sweeps) -> str:
    items = []
    for sw in sweeps:
        if sw["_has_results"]:
            continue
        grid = sw.get("grid", {})
        g = "; ".join(f"{LABELS.get(k, k)}: {', '.join(value_label(k, v) for v in vals)}" for k, vals in grid.items())
        items.append(f"<li><code>{esc(sw['_config_path'])}</code>: {esc(g)}</li>")
    if not items:
        return ""
    return ('<section id="pending"><h2>Configured but not run yet</h2><ul class="pending">' + "".join(items) +
            "</ul></section>")


# --------------------------------------------------------------------------
# page
# --------------------------------------------------------------------------
CSS = """
/* Layout: lab-notebook report. Sticky contents rail on wide screens, one column on phones. */
:root {
  --bg: #f7f8f9; --surface: #ffffff; --ink: #14181d; --ink-2: #4a525c; --ink-3: #6b737d;
  --rule: #dde1e6; --grid: #e8ebee; --accent: #1c5cab; --accent-soft: #e6eef9;
  --series-1: #2a78d6; --series-2: #eb6834; --series-3: #1baf7a;
  --prefill: #cde2fb; --decode: #fbdccc; --win: #eaf3ea; --win-ink: #1f5a1f; --warn-soft: #fbf0d6;
  --font-body: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #121417; --surface: #1a1d21; --ink: #eceef1; --ink-2: #b4bac2; --ink-3: #8d949d;
  --rule: #2c3138; --grid: #262a30; --accent: #86b6ef; --accent-soft: #1b2a3d;
  --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70;
  --prefill: #1f3a5e; --decode: #55301f; --win: #1d3320; --win-ink: #9fd59f; --warn-soft: #3a2f14; color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #121417; --surface: #1a1d21; --ink: #eceef1; --ink-2: #b4bac2; --ink-3: #8d949d;
  --rule: #2c3138; --grid: #262a30; --accent: #86b6ef; --accent-soft: #1b2a3d;
  --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70;
  --prefill: #1f3a5e; --decode: #55301f; --win: #1d3320; --win-ink: #9fd59f; --warn-soft: #3a2f14; color-scheme: dark; }

* { box-sizing: border-box; }
body { background: var(--bg); color: var(--ink); font-family: var(--font-body); font-size: 15px; line-height: 1.55;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
.page { max-width: 1180px; margin: 0 auto; padding-block: 40px 80px; display: grid; grid-template-columns: 200px minmax(0, 1fr); gap: 48px; }
nav.toc { position: sticky; top: calc(env(safe-area-inset-top, 0px) + 24px); align-self: start; font-size: 13px; }
nav.toc ol { list-style: none; margin: 0; padding: 0; display: grid; gap: 6px; }
nav.toc a { color: var(--ink-2); text-decoration: none; display: block; padding: 2px 0 2px 10px; border-left: 2px solid var(--rule); }
nav.toc a:hover, nav.toc a:focus-visible { color: var(--accent); border-left-color: var(--accent); }
nav.toc .label { font-family: var(--font-mono); font-size: 11px; letter-spacing: .06em; text-transform: uppercase; color: var(--ink-3); margin: 0 0 10px; }
main { min-width: 0; display: grid; gap: 56px; }
h1, h2, h3, h4 { text-wrap: balance; line-height: 1.2; margin: 0; }
h1 { font-size: 30px; font-weight: 600; letter-spacing: -.01em; }
h2 { font-size: 23px; font-weight: 600; }
h3 { font-size: 16px; font-weight: 600; margin-top: 8px; }
h4 { font-size: 14px; font-weight: 600; color: var(--ink-2); }
section { display: grid; gap: 16px; min-width: 0; }
section.exp { border-top: 1px solid var(--rule); padding-top: 32px; }
p { margin: 0; max-width: 70ch; }
.lede { color: var(--ink-2); font-size: 16px; }
.eyebrow { font-family: var(--font-mono); font-size: 12px; color: var(--ink-3); letter-spacing: .02em; }
.exp-head { display: grid; gap: 8px; }
.swept { font-size: 14px; color: var(--ink-2); }
code { font-family: var(--font-mono); font-size: .88em; background: var(--accent-soft); padding: 1px 5px; border-radius: 4px; }
.note { font-size: 13px; color: var(--ink-3); }
.warn { font-size: 13px; color: var(--ink); background: var(--warn-soft); border-radius: 6px; padding: 8px 12px; max-width: 75ch; }
.muted { color: var(--ink-3); }
a { color: var(--accent); }
a:focus-visible, [tabindex]:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

.intro { display: grid; gap: 12px; }
.summary-list { margin: 0; padding-left: 20px; display: grid; gap: 6px; max-width: 75ch; }

.takeaway { background: var(--accent-soft); border-radius: 8px; padding: 14px 18px; display: grid; gap: 4px; }
.takeaway h3 { margin: 0; font-size: 12px; font-family: var(--font-mono); text-transform: uppercase; letter-spacing: .06em; color: var(--accent); }

dl.settings { margin: 0; display: grid; grid-template-columns: 1fr; border-top: 1px solid var(--rule); }
dl.settings > div { display: grid; grid-template-columns: 190px minmax(0, 1fr); gap: 16px; padding: 9px 0; border-bottom: 1px solid var(--rule); }
dl.settings > div.varied { background: linear-gradient(90deg, var(--accent-soft), transparent 70%); }
dl.settings dt { font-weight: 600; font-size: 14px; padding-left: 8px; }
dl.settings dd { margin: 0; display: grid; gap: 2px; min-width: 0; }
dl.settings .val { font-size: 14px; }
dl.settings .how { font-size: 13px; color: var(--ink-3); }
.tag { font-family: var(--font-mono); font-size: 10px; text-transform: uppercase; letter-spacing: .08em; color: var(--accent);
  border: 1px solid var(--accent); border-radius: 3px; padding: 0 4px; margin-left: 6px; vertical-align: 1px; font-weight: 500; }

dl.terms { margin: 0; display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px 28px; }
dl.terms dt { font-weight: 600; font-size: 14px; }
dl.terms dd { margin: 2px 0 0; font-size: 14px; color: var(--ink-2); }

.cols { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 32px; align-items: start; }
.cols > div { display: grid; gap: 12px; min-width: 0; }

.table-wrap { overflow-x: auto; max-width: 100%; }
table { border-collapse: collapse; font-size: 13px; width: 100%; }
table.num td, table.num th { font-variant-numeric: tabular-nums; }
th, td { padding: 6px 10px; text-align: right; border-bottom: 1px solid var(--rule); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
thead th { font-weight: 600; color: var(--ink-2); vertical-align: bottom; font-size: 12px; }
thead .sub { font-weight: 400; color: var(--ink-3); }
tbody th { font-weight: 600; }
td.win { background: var(--win); color: var(--win-ink); }
.pill { display: inline-block; font-size: 12px; padding: 1px 8px; border-radius: 999px; }
.pill.early { background: color-mix(in srgb, var(--series-1) 16%, transparent); color: var(--ink); }
.pill.late { background: color-mix(in srgb, var(--series-2) 22%, transparent); color: var(--ink); font-weight: 600; }

.hists { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
figure { margin: 0; min-width: 0; }
figcaption { font-size: 13px; color: var(--ink-2); margin-top: 2px; }
svg { display: block; width: 100%; height: auto; max-width: 100%; }
svg text { font-family: var(--font-body); }
svg .tick { font-size: 10px; fill: var(--ink-3); font-variant-numeric: tabular-nums; }
svg .axis-label { font-size: 10px; fill: var(--ink-3); }
svg .panel-title { font-size: 11px; fill: var(--ink-2); font-weight: 600; }
svg .grid { stroke: var(--grid); stroke-width: 1; }
svg .axis { stroke: var(--ink-3); stroke-width: 1; }
svg .bar { fill: var(--series-1); }
svg .hit { fill: transparent; cursor: default; }
svg .hit:hover + .bar, svg .bar:hover { opacity: .8; }
svg .line { fill: none; stroke-width: 2; stroke-linejoin: round; }
svg .line.s1 { stroke: var(--series-1); } svg .line.s2 { stroke: var(--series-2); } svg .line.s3 { stroke: var(--series-3); }
svg .dot { stroke: var(--surface); stroke-width: 2; }
svg .dot.s1 { fill: var(--series-1); } svg .dot.s2 { fill: var(--series-2); } svg .dot.s3 { fill: var(--series-3); }
.multiples { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 12px 20px; }
.multiples svg { background: var(--surface); border-radius: 6px; }
.legend { display: flex; gap: 18px; font-size: 13px; color: var(--ink-2); flex-wrap: wrap; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.sw { width: 14px; height: 3px; border-radius: 2px; display: inline-block; }
.sw.s1 { background: var(--series-1); } .sw.s2 { background: var(--series-2); } .sw.s3 { background: var(--series-3); }

.topo-fig { background: var(--surface); border-radius: 8px; padding: 12px; }
svg .link { stroke: var(--rule); stroke-width: 1.2; }
svg .switch { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1; }
svg .server { fill: var(--bg); stroke: var(--rule); }
svg .inst.prefill { fill: var(--prefill); } svg .inst.decode { fill: var(--decode); }
svg .node-label { font-size: 10px; fill: var(--ink); }
svg .inst-label { font-size: 9px; fill: var(--ink); font-family: var(--font-mono); }
.key { display: inline-block; width: 11px; height: 11px; border-radius: 2px; vertical-align: -1px; margin: 0 4px 0 8px; }
.key.prefill { background: var(--prefill); margin-left: 0; } .key.decode { background: var(--decode); }

ul.pending { margin: 0; padding-left: 20px; display: grid; gap: 6px; font-size: 14px; color: var(--ink-2); }

#tip { position: fixed; pointer-events: none; background: var(--ink); color: var(--bg); font-size: 12px; padding: 5px 8px;
  border-radius: 5px; max-width: 260px; z-index: 20; font-variant-numeric: tabular-nums; }

@media (max-width: 900px) {
  .page { grid-template-columns: minmax(0, 1fr); gap: 24px; padding-block: 24px 56px; }
  nav.toc { position: static; }
  nav.toc ol { grid-template-columns: repeat(auto-fill, minmax(160px, 1fr)); }
  .cols { grid-template-columns: minmax(0, 1fr); }
  .hists { grid-template-columns: minmax(0, 1fr); }
  dl.settings > div { grid-template-columns: minmax(0, 1fr); gap: 2px; }
  dl.settings dt { padding-left: 0; }
  h1 { font-size: 25px; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
"""

JS = """
(() => {
  const tip = document.getElementById('tip');
  const show = (el, x, y) => { tip.textContent = el.dataset.tip; tip.hidden = false;
    const r = tip.getBoundingClientRect();
    tip.style.left = Math.min(x + 12, innerWidth - r.width - 8) + 'px';
    tip.style.top = Math.max(8, y - r.height - 10) + 'px'; };
  document.addEventListener('pointermove', e => {
    const el = e.target.closest('[data-tip]');
    if (el) show(el, e.clientX, e.clientY); else tip.hidden = true;
  });
  document.addEventListener('pointerleave', () => { tip.hidden = true; });
})();
"""


def build() -> str:
    sweeps = load_sweeps()
    base = load_config()
    perf = PerfModel(base, ROOT)
    ran = [s for s in sweeps if s["_has_results"]]
    toc = "".join(f'<li><a href="#{esc(s["name"])}">{esc(TITLES.get(s["name"], s["name"]))}</a></li>' for s in ran)
    total_runs = sum(len(s["_rows"]) for s in ran)
    sections = "".join(experiment_section(s, perf) for s in ran)
    return f"""<title>Binding Experiments Report</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;600&display=swap">
<style>{CSS}</style>
<div class="page">
  <nav class="toc" aria-label="Contents">
    <p class="label">Contents</p>
    <ol>
      <li><a href="#terms">How to read the results</a></li>
      <li><a href="#common">Shared setup</a></li>
      {toc}
      <li><a href="#pending">Not run yet</a></li>
    </ol>
  </nav>
  <main>
    <header class="intro">
      <p class="eyebrow">6.5820 project · early vs. late decode binding · flow-level simulator</p>
      <h1>Experiments so far</h1>
      <p class="lede">{len(ran)} sweeps, {total_runs} simulation runs. Each section lists the workload, the network and
      the placement used, marks what was swept, and compares the three binding policies on second-token latency.</p>
      <ul class="summary-list">
        <li>Early binding wins almost everywhere, including many settings where the median rho is below 1.</li>
        <li>Late binding beats early only on the bursty Azure code trace at high load and heavy
        oversubscription: clearly at 70 req/s and 8:1 (mean 8.21 s vs 9.21 s), narrowly at 40 req/s and 4:1.</li>
        <li>Every experiment so far uses one NIC per server to size the fabric, P:D 1:1, and the
        <code>by_server</code> placement, so all KV transfers cross racks and share the same uplinks.</li>
        <li>The Mooncake trace's timestamps are quantised to ~3 s, so its requests arrive in groups of ~17.
        Its sweeps are bursty even though the mean rate is only about 5.5 req/s.</li>
        <li>Chunked prefill (the last two sweeps) raises TTFT on prefill-only nodes and pushes the binding result
        both ways: early binding gains at moderate congestion, late binding's lead grows on the bursty trace at 8:1.</li>
        <li>Background traffic was always steady (duty cycle 1). Bursty background, router staleness, and
        rack-mixed placement have not been tested yet.</li>
      </ul>
    </header>
    {metrics_section()}
    {common_section(base, perf)}
    {sections}
    {not_run_section(sweeps)}
    <p class="note">Generated by <code>python -m analysis.make_report</code> from <code>configs/sweep_*.yaml</code>,
    the traces in <code>data/traces/</code> and <code>results/*/summary.csv</code>.</p>
  </main>
</div>
<div id="tip" hidden></div>
<script>{JS}</script>
"""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build())
    print("wrote", OUT)


if __name__ == "__main__":
    main()

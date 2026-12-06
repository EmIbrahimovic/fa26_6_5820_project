"""Build an HTML report of what the Engram agents ran.

  .venv/bin/python -m engram.make_report        # writes reports/engram.html

Everything comes from engram/: the Archive (each agent's experiments,
score files, notes and final code), the Research Digest, runs.csv,
refs.json and agents_meta.json. Each agent's final policy is re-run on the
dev and held-out suites under the current (3-salt) scoring, so all agents
are compared on one scale; results are cached in engram/report_cache.json
by source hash, so re-running the report is cheap.
"""
from __future__ import annotations

import hashlib
import html
import json
import math
import re
from pathlib import Path

from analysis.make_report import CSS as BASE_CSS, JS, esc, fmt_num
from engram import playground as pg

E = pg.ENGRAM
ARCHIVE = E / "Archive"
OUT = pg.ROOT / "reports" / "engram.html"
CACHE = E / "report_cache.json"

SCEN_SHORT = {
    "mc_oversub8_bg60": "Mooncake, 8:1, 60% bg",
    "code_70rps_oversub8": "Azure code 70 req/s, 8:1",
    "code_40rps_oversub4": "Azure code 40 req/s, 4:1",
    "code_70rps_chunk2048": "Azure code 70 req/s, chunked",
    "conv_bursty_bg_stale": "Azure conv, bursty bg, 100 ms stale",
    "mc_rackmixed_oversub4": "Mooncake, rack-mixed, 4:1",
    "synth_long_poisson": "Synthetic 8k prompts, Poisson",
    "code_flowcap10": "Azure code, 10 Gb/s flow cap",
    "pd_1to3_stale1s": "P:D 1:3, 1 s stale",
    "mcconv_oversub4_bg40": "Mooncake conversation, 4:1",
    "code_55rps_oversub2_bursty": "Azure code 55 req/s, 2:1, bursty bg",
    "conv_instmixed_pd2to1": "Azure conv, instance-mixed, P:D 2:1",
}


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def read_score(path: Path) -> dict:
    vals = dict(l.split(": ", 1) for l in path.read_text().splitlines() if ": " in l)
    per = {k: float(v) for k, v in vals.items() if k in SCEN_SHORT}
    try:
        score = float(vals.get("score", "nan"))
    except ValueError:
        score = math.inf
    return {"score": score, "status": vals.get("status", "?"),
            "wall": float(vals.get("wall_s", "nan")), "per": per}


def parse_notes(path: Path) -> dict[str, str]:
    """'- exp_NNN: <score> — <description>' lines an agent wrote in notes.md."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        m = re.match(r"^- (exp_\d+)\s*[:=]\s*(.*)$", line)
        if not m:
            continue
        rest = m.group(2)
        desc = rest.split("—", 1)[1] if "—" in rest else rest
        out.setdefault(m.group(1), desc.strip())
    return out


def top_comment(path: Path) -> str:
    lines = []
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            lines.append(line[1:].strip())
        elif lines:
            break
    return "\n".join(lines)


def digest_sections() -> list[tuple[str, str]]:
    text = (E / "research_digest.md").read_text()
    parts = re.split(r"^## ", text, flags=re.M)[1:]
    return [(p.split("\n", 1)[0].strip(), p.split("\n", 1)[1] if "\n" in p else "") for p in parts]


def load_agents() -> list[dict]:
    meta = json.loads((E / "agents_meta.json").read_text())
    digest = dict(digest_sections())
    agents = []
    for d in sorted(ARCHIVE.glob("agent_*"), key=lambda p: int(p.name.split("_")[1])):
        n = int(d.name.split("_")[1])
        notes = parse_notes(d / "notes.md")
        exps, quick = [], 0
        for root, prefix in ((d / "experiments", ""), (d / "variants" / "experiments", "variants/")):
            for e in sorted(root.glob("*")) if root.exists() else []:
                if e.name.startswith("quick_"):
                    quick += 1
                    continue
                s = read_score(e / "score.txt")
                exps.append({"name": prefix + e.name, "variant": bool(prefix), **s,
                             "note": notes.get(e.name, "") if not prefix else ""})
        agents.append({"n": n, "dir": d, "exps": exps, "quick": quick, "meta": meta.get(str(n), {}),
                       "summary": digest.get(f"Agent {n} Summary", ""),
                       "approach": top_comment(d / "new_algorithm.py")})
    return agents


def evaluate(path: Path, cache: dict) -> dict:
    """Dev + held-out results of a policy file under the current scoring (cached by source hash)."""
    key = hashlib.sha1(path.read_bytes() + pg.suite_hash("dev").encode() + pg.suite_hash("test").encode()).hexdigest()
    if key not in cache:
        print("evaluating", path.relative_to(pg.ROOT), flush=True)
        cache[key] = {s: pg.run_suite(str(path), s) for s in ("dev", "test")}
        CACHE.write_text(json.dumps(cache))
    return cache[key]


def res_off0(src: Path, tmp_dir: Path) -> Path | None:
    text = src.read_text()
    if not re.search(r"^RES_OFF = 1\b", text, flags=re.M):
        return None
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out = tmp_dir / f"{src.parent.name}_res_off0.py"
    out.write_text(re.sub(r"^RES_OFF = 1\b", "RES_OFF = 0", text, flags=re.M))
    return out


# --------------------------------------------------------------------------
# small render helpers
# --------------------------------------------------------------------------
def md(text: str) -> str:
    """Tiny markdown subset used in agent summaries: ### headings, - / 1. lists, *em*, **strong**, `code`."""
    def inline(s):
        s = esc(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<em>\1</em>", s)
        return s
    out, in_list = [], False
    for raw in text.splitlines():
        line = raw.rstrip()
        m_h = re.match(r"^###\s+(.*)", line)
        m_li = re.match(r"^(\s*)(?:[-*]|\d+\.)\s+(.*)", line)
        if m_h:
            if in_list:
                out.append("</ul>"); in_list = False
            out.append(f"<h4>{inline(m_h.group(1))}</h4>")
        elif m_li:
            if not in_list:
                out.append('<ul class="md">'); in_list = True
            cls = ' class="sub"' if len(m_li.group(1)) >= 2 else ""
            out.append(f"<li{cls}>{inline(m_li.group(2))}</li>")
        elif line.strip():
            if in_list:
                out.append("</ul>"); in_list = False
            out.append(f"<p>{inline(line)}</p>")
    if in_list:
        out.append("</ul>")
    return "".join(out)


def ratio_cell(v: float | None) -> str:
    """Diverging tint: blue = better than the better baseline, red = worse, gray band within 1%."""
    if v is None or not math.isfinite(v):
        return '<td class="muted">–</td>'
    d = v - 1.0
    a = abs(d)
    step = 0 if a < 0.01 else 1 if a < 0.04 else 2 if a < 0.08 else 3
    cls = "d0" if step == 0 else ("b" if d < 0 else "r") + str(step)
    tip = f"ratio {v:.3f}: " + ("within 1% of the better baseline" if step == 0 else
                                f"{a * 100:.1f}% {'better' if d < 0 else 'worse'} than the better baseline")
    return f'<td class="{cls}" data-tip="{esc(tip)}">{v:.3f}</td>'


def fmt_s(v):
    return "–" if v is None or not math.isfinite(v) else f"{v:.4f}"


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------
def progress_svg(agents: list[dict], refs_by_agent: dict[int, dict]) -> str:
    """Every full experiment's score, in run order, one colour per agent, with
    each agent's running best and the early/late baselines of its scoring."""
    pts = []
    x = 0
    spans = []
    for a in agents:
        start = x
        for e in a["exps"]:
            if e["variant"] or e["status"] != "OK" or not math.isfinite(e["score"]):
                continue
            pts.append((x, e, a["n"]))
            x += 1
        spans.append((a["n"], start, x - 1))
        x += 1.5  # gap between agents
    xmax = x - 1.5
    ys = [p[1]["score"] for p in pts] + [r for refs in refs_by_agent.values() for r in refs.values()]
    lo = math.floor(min(ys) * 20) / 20 - 0.0
    hi = math.ceil(max(ys) * 20) / 20
    W, H = 860, 320
    ml, mr, mt, mb = 46, 70, 30, 44
    pw, ph = W - ml - mr, H - mt - mb

    def X(v):
        return ml + v / max(xmax, 1) * pw

    def Y(v):
        return mt + (hi - v) / (hi - lo) * ph

    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Score of every full experiment, by agent">']
    t = lo
    while t <= hi + 1e-9:
        s.append(f'<line class="grid" x1="{ml}" x2="{W - mr}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>')
        s.append(f'<text class="tick" x="{ml - 6}" y="{Y(t) + 3.5:.1f}" text-anchor="end">{t:.2f}</text>')
        t += 0.05
    s.append(f'<line class="axis" x1="{ml}" x2="{W - mr}" y1="{mt + ph}" y2="{mt + ph}"/>')
    # baselines per agent span (scoring changed after agent 2)
    for n, x0, x1 in spans:
        refs = refs_by_agent[n]
        for name, v in refs.items():
            s.append(f'<line class="ref" x1="{X(x0 - 0.4):.1f}" x2="{X(x1 + 0.4):.1f}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
            s.append(f'<line class="hit-line" x1="{X(x0 - 0.4):.1f}" x2="{X(x1 + 0.4):.1f}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" '
                     f'data-tip="{esc(f"{name} binding: {v:.4f} under agent {n}’s scoring")}"/>')
        s.append(f'<text class="tick" x="{(X(x0) + X(x1)) / 2:.1f}" y="{mt + ph + 16}" text-anchor="middle">Agent {n}</text>')
        s.append(f'<text class="axis-label" x="{(X(x0) + X(x1)) / 2:.1f}" y="{mt + ph + 30}" text-anchor="middle">'
                 f'{int(round(x1 - x0)) + 1} full runs</text>')
    last = spans[-1]
    for name, v in refs_by_agent[last[0]].items():
        s.append(f'<text class="ref-label" x="{X(last[2] + 0.6):.1f}" y="{Y(v) + 3.5:.1f}">{name}</text>')
    # scoring-change divider
    for i in range(1, len(spans)):
        if refs_by_agent[spans[i][0]] != refs_by_agent[spans[i - 1][0]]:
            xd = (X(spans[i - 1][2]) + X(spans[i][1])) / 2
            s.append(f'<line class="divider" x1="{xd:.1f}" x2="{xd:.1f}" y1="{mt - 8}" y2="{mt + ph}"/>')
            s.append(f'<text class="axis-label" x="{xd + 4:.1f}" y="{mt - 12}">scoring: 1 salt → 3 salts</text>')
    # running best (step line) and dots
    for k, a in enumerate(agents, 1):
        mine = [(x, e) for x, e, n in pts if n == a["n"]]
        best, d = math.inf, []
        for i, (x, e) in enumerate(mine):
            nb = min(best, e["score"])
            if i == 0:
                d.append(f"M{X(x):.1f},{Y(nb):.1f}")
            else:
                d.append(f"H{X(x):.1f} V{Y(nb):.1f}")
            best = nb
        if d:
            s.append(f'<path class="best s{k}" d="{" ".join(d)}"/>')
        for x, e in mine:
            note = e["note"][:160] + ("…" if len(e["note"]) > 160 else "")
            tip = f"Agent {a['n']} {e['name']}: {e['score']:.4f}" + (f" — {note}" if note else "")
            s.append(f'<circle class="dot s{k}" cx="{X(x):.1f}" cy="{Y(e["score"]):.1f}" r="4.5"/>')
            s.append(f'<circle class="hit" cx="{X(x):.1f}" cy="{Y(e["score"]):.1f}" r="10" data-tip="{esc(tip)}"/>')
    s.append(f'<text class="axis-label" x="{ml - 38}" y="{mt - 12}">score (lower is better)</text>')
    s.append("</svg>")
    return "".join(s)


def scoreboard_svg(rows: list[tuple[str, float, float, int]]) -> str:
    """Dev vs held-out score per policy: dumbbell-free paired dots on one axis."""
    W = 860
    rh = 30
    ml, mr, mt, mb = 230, 30, 26, 34
    H = mt + mb + rh * len(rows)
    vals = [v for _, d, t, _ in rows for v in (d, t) if v is not None]
    lo = math.floor(min(vals) * 20) / 20
    hi = math.ceil(max(vals) * 20) / 20
    pw = W - ml - mr

    def X(v):
        return ml + (v - lo) / (hi - lo) * pw

    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Dev and held-out score per policy">']
    t = lo
    while t <= hi + 1e-9:
        s.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{mt - 6}" y2="{H - mb}"/>')
        s.append(f'<text class="tick" x="{X(t):.1f}" y="{H - mb + 15}" text-anchor="middle">{t:.2f}</text>')
        t += 0.05
    s.append(f'<line class="one" x1="{X(1):.1f}" x2="{X(1):.1f}" y1="{mt - 6}" y2="{H - mb}"/>')
    s.append(f'<text class="axis-label" x="{X(1) + 4:.1f}" y="{mt - 10}">1.0 = better of early/late, everywhere</text>')
    for i, (name, dev, test, _) in enumerate(rows):
        y = mt + rh * i + rh / 2
        s.append(f'<text class="row-label" x="{ml - 12}" y="{y + 4:.1f}" text-anchor="end">{esc(name)}</text>')
        if dev is not None and test is not None:
            s.append(f'<line class="pair" x1="{X(dev):.1f}" x2="{X(test):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        for v, cls, lab in ((dev, "dev", "dev"), (test, "test", "held-out")):
            if v is None:
                continue
            s.append(f'<circle class="pt {cls}" cx="{X(v):.1f}" cy="{y:.1f}" r="5"/>')
            s.append(f'<circle class="hit" cx="{X(v):.1f}" cy="{y:.1f}" r="11" data-tip="{esc(f"{name}, {lab}: {v:.4f}")}"/>')
    s.append(f'<text class="axis-label" x="{ml + pw / 2:.1f}" y="{H - 4}" text-anchor="middle">score (lower is better)</text>')
    s.append("</svg>")
    return "".join(s)


# --------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------
def agent_section(a: dict, ev: dict, ev0: dict | None) -> str:
    n = a["n"]
    meta = a["meta"]
    full = [e for e in a["exps"] if e["status"] == "OK" and not e["variant"]]
    variants = [e for e in a["exps"] if e["variant"]]
    best = min(full, key=lambda e: e["score"]) if full else None
    rows, running = [], math.inf
    for e in a["exps"]:
        is_best = e is best
        new_best = (not e["variant"] and e["status"] == "OK" and e["score"] < running)
        if new_best:
            running = e["score"]
        score = "–" if not math.isfinite(e["score"]) else f"{e['score']:.4f}"
        flag = '<span class="tag">best</span>' if is_best else ('<span class="tag soft">new low</span>' if new_best else "")
        rows.append(f'<tr{" class=best-row" if is_best else ""}><td><code>{esc(e["name"])}</code></td>'
                    f'<td>{score}{flag}</td><td>{esc(e["status"])}</td>'
                    f'<td class="wrap">{esc(e["note"]) if e["note"] else "<span class=muted>(variant run, see notes.md)</span>" if e["variant"] else ""}</td></tr>')
    total, _ = pg.score(ev["dev"], pg.refs("dev"))
    held, _ = pg.score(ev["test"], pg.refs("test"))
    held0 = pg.score(ev0["test"], pg.refs("test"))[0] if ev0 else None
    dur = meta.get("duration_s")
    facts = [
        ("Runtime", esc(meta.get("runtime", "?"))),
        ("Wall time / tokens / tool calls",
         f"{dur / 60:.0f} min / {meta.get('tokens', 0):,} / {meta.get('tool_calls', '?')}" if dur else "–"),
        ("Experiments", f"{len(full)} full runs, {a['quick']} quick partial runs"
                        + (f", {len(variants)} variant runs from <code>variants/</code>" if variants else "")),
        ("Scoring while it ran", esc(meta.get("scoring", "?"))),
        ("Best recorded score", f"{best['score']:.4f} (<code>{esc(best['name'])}</code>)" if best else "–"),
        ("Final policy, current scoring", f"dev {total:.4f} · held-out {held:.4f}"
                                          + (f" · held-out with RES_OFF=0 {held0:.4f}" if held0 is not None else "")),
    ]
    if meta.get("orchestrator"):
        facts.append(("Orchestrator", esc(meta["orchestrator"])))
    facts_html = "".join(f"<div><dt>{k}</dt><dd><span class=val>{v}</span></dd></div>" for k, v in facts)
    rel = a["dir"].relative_to(pg.ROOT)
    return f"""
<section class="exp" id="agent-{n}">
  <div class="exp-head">
    <p class="eyebrow">{esc(rel)}/</p>
    <h2>Agent {n}</h2>
  </div>
  <dl class="settings">{facts_html}</dl>
  <details><summary>Approach, as described at the top of its final code</summary><pre class="code-note">{esc(a["approach"])}</pre></details>
  <h3>Every experiment it ran</h3>
  <p class="note">Descriptions are the agent's own one-line notes from <code>notes.md</code>, as written while it worked.
  "New low" marks a run that beat every earlier run of the same agent.</p>
  <div class="table-wrap"><table class="num exps"><thead><tr><th>Run</th><th>Score</th><th>Status</th><th>What changed (agent's note)</th></tr></thead>
  <tbody>{"".join(rows)}</tbody></table></div>
  <details open><summary>Its summary for the next agent (from the Research Digest)</summary><div class="summary-md">{md(a["summary"])}</div></details>
</section>"""


def scenario_table(policies: list[tuple[str, dict]], suite: str) -> str:
    ref = pg.refs(suite)
    names = list(next(iter(policies))[1][suite].keys()) if policies else []
    head = "".join(f"<th>{esc(p)}</th>" for p, _ in policies)
    body = []
    per_all = {p: pg.score(ev[suite], ref)[1] for p, ev in policies}
    for sname in names:
        e, l = ref["early"][sname], ref["late"][sname]
        better = "early" if e["second_mean"] <= l["second_mean"] else "late"
        cells = "".join(ratio_cell(per_all[p].get(sname)) for p, _ in policies)
        body.append(f'<tr><th><span class="scen">{esc(SCEN_SHORT.get(sname, sname))}</span>'
                    f'<span class="sub-id"><code>{esc(sname)}</code> · better mean: <span class="pill {better}">{better}</span></span></th>'
                    f'<td>{e["second_mean"]:.2f} / {e["second_p99"]:.1f}</td><td>{l["second_mean"]:.2f} / {l["second_p99"]:.1f}</td>{cells}</tr>')
    totals = "".join(f"<td><strong>{pg.score(ev[suite], ref)[0]:.3f}</strong></td>" for _, ev in policies)
    body.append(f'<tr class="total"><th>Score (geometric mean)</th><td></td><td></td>{totals}</tr>')
    return (f'<div class="table-wrap"><table class="num ratios"><thead><tr><th>Scenario</th>'
            f'<th>Early<br><span class="sub">mean / p99 (s)</span></th><th>Late<br><span class="sub">mean / p99 (s)</span></th>'
            f'{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


EXTRA_CSS = """
.series-key { display: flex; gap: 18px; flex-wrap: wrap; font-size: 13px; color: var(--ink-2); }
.series-key span { display: inline-flex; gap: 6px; align-items: center; }
.dotkey { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.dotkey.s1 { background: var(--series-1); } .dotkey.s2 { background: var(--series-2); } .dotkey.s3 { background: var(--series-3); }
.dotkey.dev { background: var(--ink-3); } .dotkey.test { background: var(--surface); border: 2px solid var(--ink); width: 11px; height: 11px; }
.dashkey { width: 18px; border-top: 2px dashed var(--ink-3); display: inline-block; }
.chart-card { background: var(--surface); border-radius: 8px; padding: 14px 14px 8px; display: grid; gap: 10px; }
svg .best { fill: none; stroke-width: 2; stroke-linejoin: round; opacity: .55; }
svg .best.s1 { stroke: var(--series-1); } svg .best.s2 { stroke: var(--series-2); } svg .best.s3 { stroke: var(--series-3); }
svg .ref { stroke: var(--ink-3); stroke-width: 1.5; stroke-dasharray: 5 4; }
svg .hit-line { stroke: transparent; stroke-width: 10; }
svg .ref-label { font-size: 10px; fill: var(--ink-2); }
svg .divider { stroke: var(--rule); stroke-width: 1.5; }
svg .one { stroke: var(--ink-3); stroke-width: 1.5; stroke-dasharray: 3 3; }
svg .row-label { font-size: 12px; fill: var(--ink); }
svg .pair { stroke: var(--rule); stroke-width: 3; stroke-linecap: round; }
svg .pt.dev { fill: var(--ink-3); stroke: var(--surface); stroke-width: 2; }
svg .pt.test { fill: var(--surface); stroke: var(--ink); stroke-width: 2; }
:root { --div-b: #257de0; --div-r: #ec4647; --div-0: #efefef; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --div-b: #338ced; --div-r: #eb6263; --div-0: #383838; } }
:root[data-theme="dark"] { --div-b: #338ced; --div-r: #eb6263; --div-0: #383838; }
table.ratios td.d0 { background: color-mix(in srgb, var(--div-0) 60%, transparent); }
table.ratios td.b1 { background: color-mix(in srgb, var(--div-b) 14%, transparent); }
table.ratios td.b2 { background: color-mix(in srgb, var(--div-b) 28%, transparent); }
table.ratios td.b3 { background: color-mix(in srgb, var(--div-b) 44%, transparent); }
table.ratios td.r1 { background: color-mix(in srgb, var(--div-r) 14%, transparent); }
table.ratios td.r2 { background: color-mix(in srgb, var(--div-r) 28%, transparent); }
table.ratios td.r3 { background: color-mix(in srgb, var(--div-r) 44%, transparent); }
table.ratios td { border-left: 2px solid var(--surface); }
table.ratios tbody th { display: grid; gap: 1px; font-weight: 600; }
table.ratios .sub-id { font-weight: 400; } table.ratios .sub-id code { font-size: 10.5px; background: none; padding: 0; color: var(--ink-3); }
table.ratios tr.total th, table.ratios tr.total td { border-top: 2px solid var(--rule); }
.divkey { display: flex; gap: 14px; flex-wrap: wrap; font-size: 12.5px; color: var(--ink-2); align-items: center; }
.divkey i { display: inline-block; width: 22px; height: 14px; border-radius: 3px; vertical-align: -3px; margin-right: 5px; font-style: normal; }
.divkey .b3 { background: color-mix(in srgb, var(--div-b) 44%, transparent); } .divkey .b1 { background: color-mix(in srgb, var(--div-b) 14%, transparent); }
.divkey .d0 { background: color-mix(in srgb, var(--div-0) 60%, transparent); }
.divkey .r1 { background: color-mix(in srgb, var(--div-r) 14%, transparent); } .divkey .r3 { background: color-mix(in srgb, var(--div-r) 44%, transparent); }
table.exps td.wrap { white-space: normal; text-align: left; min-width: 320px; max-width: 640px; color: var(--ink-2); }
table.exps tr.best-row td { background: var(--win); }
table.exps th:last-child { text-align: left; }
table.ratios .pill { font-size: 10.5px; padding: 0 6px; }
.tag.soft { color: var(--ink-3); border-color: var(--rule); }
details { background: var(--surface); border-radius: 8px; padding: 10px 14px; }
details > summary { cursor: pointer; font-weight: 600; font-size: 14px; }
details[open] > summary { margin-bottom: 10px; }
pre.code-note { font-family: var(--font-mono); font-size: 12px; white-space: pre-wrap; margin: 0; color: var(--ink-2); }
.summary-md { display: grid; gap: 6px; font-size: 14px; }
.summary-md h4 { margin-top: 10px; }
.summary-md ul.md { margin: 0; padding-left: 20px; display: grid; gap: 4px; max-width: 80ch; }
.summary-md li.sub { margin-left: 18px; list-style: circle; color: var(--ink-2); }
ol.flow { margin: 0; padding-left: 20px; display: grid; gap: 6px; max-width: 75ch; }
"""


def build() -> str:
    agents = load_agents()
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    refs_dev, refs_test = pg.refs("dev"), pg.refs("test")
    tmp = E / ".report_tmp"
    evs, ev0s = {}, {}
    for a in agents:
        f = a["dir"] / "new_algorithm.py"
        evs[a["n"]] = evaluate(f, cache)
        f0 = res_off0(f, tmp)
        ev0s[a["n"]] = evaluate(f0, cache) if f0 else None
    base_ev = {p: {"dev": refs_dev[p], "test": refs_test[p]} for p in ("early", "late", "threshold")}

    # Baselines each agent was scored against (scoring changed after agent 2).
    old = {"early": 1.017226, "late": 1.148728}  # single-salt references printed during agents 1-2
    new = {p: pg.score(refs_dev[p], refs_dev)[0] for p in ("early", "late")}
    refs_by_agent = {a["n"]: (old if "single" in a["meta"].get("scoring", "") else new) for a in agents}

    board = [(f"{p} binding", pg.score(base_ev[p]["dev"], refs_dev)[0], pg.score(base_ev[p]["test"], refs_test)[0], 0)
             for p in ("late", "threshold", "early")]
    board += [(f"Agent {a['n']} final policy", pg.score(evs[a["n"]]["dev"], refs_dev)[0],
               pg.score(evs[a["n"]]["test"], refs_test)[0], a["n"]) for a in agents]

    pol_cols = [("Early", base_ev["early"]), ("Late", base_ev["late"]), ("Threshold", base_ev["threshold"])] + \
               [(f"Agent {a['n']}", evs[a["n"]]) for a in agents]
    # the early/late absolute columns are already shown; ratio columns for all policies
    n_full = sum(1 for a in agents for e in a["exps"] if e["status"] == "OK")
    n_quick = sum(a["quick"] for a in agents)
    best_meta = json.loads((E / "best" / "meta.json").read_text())
    last = agents[-1]["n"]
    final_dev = pg.score(evs[last]["dev"], refs_dev)[0]
    final_test = pg.score(evs[last]["test"], refs_test)[0]
    early_test = pg.score(refs_test["early"], refs_test)[0]

    harness_notes = [(t, b) for t, b in digest_sections() if t.startswith("Harness note")]
    notes_html = "".join(f"<details><summary>{esc(t)}</summary><div class='summary-md'>{md(b)}</div></details>"
                         for t, b in harness_notes)
    toc_agents = "".join(f'<li><a href="#agent-{a["n"]}">Agent {a["n"]}</a></li>' for a in agents)
    agent_html = "".join(agent_section(a, evs[a["n"]], ev0s[a["n"]]) for a in agents)
    off0_rows = "".join(
        f"<tr><th>Agent {a['n']}</th><td>{pg.score(evs[a['n']]['test'], refs_test)[0]:.4f}</td>"
        f"<td>{pg.score(ev0s[a['n']]['test'], refs_test)[0]:.4f}</td></tr>" for a in agents if ev0s[a["n"]])

    return f"""<title>Engram Agent Runs Report</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;600&display=swap">
<style>{BASE_CSS}{EXTRA_CSS}</style>
<div class="page">
  <nav class="toc" aria-label="Contents">
    <p class="label">Contents</p>
    <ol>
      <li><a href="#how">How the harness works</a></li>
      <li><a href="#scoreboard">Scoreboard</a></li>
      <li><a href="#progress">Every experiment</a></li>
      <li><a href="#scenarios">Per scenario</a></li>
      {toc_agents}
      <li><a href="#orchestrator">Orchestrator notes</a></li>
      <li><a href="#repro">Reproduce</a></li>
    </ol>
  </nav>
  <main>
    <header class="intro">
      <p class="eyebrow">6.5820 project · binding-policy search · Engram harness (Karimi et al., CAIS '26)</p>
      <h1>What the agents ran</h1>
      <p class="lede">{len(agents)} agents ran one after another, each with a fresh context, and together made {n_full} full
      evaluation runs ({n_quick} more quick partial checks). The last policy scores {final_dev:.3f} on the dev scenarios and
      {final_test:.3f} on held-out scenarios no agent saw, against {early_test:.3f} for early binding, the better baseline.</p>
      <ul class="summary-list">
        <li><strong>Early binding's losses come from the router forgetting its own decisions</strong>, not from binding too early.
        Requests bound early but still waiting for prefill have no transfers yet, so their KV piles onto one decode rack.
        Once the router tracks its commitments (agent 1), early binding wins every dev scenario.</li>
        <li><strong>The rho ≥ 1 threshold never helps.</strong> All three agents' policies bind every request early (<code>frac_early</code> = 1.0).</li>
        <li><strong>After binding, prefill queueing is the lever.</strong> Agent 2 reserves 2 of 16 prefill instances for small prompts (their wait drops from ~1.5 s to ~0.1 s);
        agent 3 tightens that reserve while the network is backlogged and breaks prefill ties by expected transfer cost.</li>
        <li><strong>Noise is large.</strong> About 15 huge transfers decide p99 in four scenarios, and which spine the hash puts them on moves a scenario by 3–10%.
        The scoring was changed after agent 2 to average 3 hash salts; score differences under ~1–2% are not evidence.</li>
      </ul>
    </header>

    <section id="how">
      <h2>How the harness works</h2>
      <ol class="flow">
        <li><code>harness prepare</code> sets up <code>engram/workspace/</code>: the previous agent's final code as
        <code>new_algorithm.py</code>, and the agent prompt (the paper's Fig. 25 lifecycle, adapted).</li>
        <li>A fresh agent reads <code>task.md</code>, the Research Digest and, as needed, the Archive. It loops
        hypothesis → code → <code>run_simulation</code> → analysis, writing notes as it goes.</li>
        <li><code>run_simulation</code> checks the policy only reads what a real router could see, runs it on 9 dev scenarios
        (each under 3 ECMP hash salts since agent 3), and records <code>experiments/exp_NNN/</code>.</li>
        <li><code>harness finalize</code> archives the workspace, appends the agent's "Summary for Next Agent" to the digest,
        verifies the best score from the score files (not from the agent's claim), checks that no protected file changed,
        and scores any new best on the held-out suite.</li>
      </ol>
      <p><strong>Score</strong>: for each scenario, √(mean ÷ best baseline mean × p99 ÷ best baseline p99), where "best baseline" is the better of
      early and late binding for that metric; the score is the geometric mean over scenarios. Lower is better, and below 1.0 beats both baselines.</p>
    </section>

    <section id="scoreboard">
      <h2>Scoreboard</h2>
      <p>Every policy re-run under the current scoring (3 hash salts), so agents 1 and 2 are on the same scale as agent 3.
      The held-out suite uses other trace slices, another seed and three settings not in the dev suite.</p>
      <div class="chart-card">
        <div class="series-key"><span><i class="dotkey dev"></i>dev (9 scenarios)</span><span><i class="dotkey test"></i>held-out (12 scenarios)</span></div>
        {scoreboard_svg(board)}
      </div>
      <div class="table-wrap"><table class="num"><thead><tr><th>Policy</th><th>Dev</th><th>Held-out</th></tr></thead><tbody>
      {"".join(f"<tr><th>{esc(n)}</th><td>{d:.4f}</td><td>{t:.4f}</td></tr>" for n, d, t, _ in board)}
      </tbody></table></div>
      <p class="note">Second noise sample: shifting the reserved prefill set by one index (<code>RES_OFF=0</code>) changes nothing about the
      mechanism but draws different hash inputs. Held-out scores:</p>
      <div class="table-wrap"><table class="num" style="max-width:420px"><thead><tr><th>Policy</th><th>RES_OFF=1 (submitted)</th><th>RES_OFF=0</th></tr></thead>
      <tbody>{off0_rows}</tbody></table></div>
      <p class="note">The harness's global best is <code>{esc(best_meta["experiment"])}</code>, copied to <code>engram/best/policy.py</code>.</p>
    </section>

    <section id="progress">
      <h2>Every experiment, in run order</h2>
      <p>Each dot is one full evaluation run; the faint step line is that agent's best so far. Dashed lines are early and late binding
      under the scoring the agent saw. Hover a dot for the agent's own note on what it changed.</p>
      <div class="chart-card">
        <div class="series-key">{"".join(f'<span><i class="dotkey s{k}"></i>Agent {a["n"]}</span>' for k, a in enumerate(agents, 1))}
        <span><i class="dashkey"></i>early / late baseline</span></div>
        {progress_svg(agents, refs_by_agent)}
      </div>
      <p class="note">Agents 1 and 2 scored with one hash salt, agent 3 with three, so scores on either side of the divider are not directly
      comparable. Each agent also re-ran its predecessor's code first: agent 2's first run reproduces agent 1's 0.9778, and agent 3's first run
      re-scores agent 2's code under the new scoring (0.9560).</p>
    </section>

    <section id="scenarios">
      <h2>Per scenario</h2>
      <p>Each cell is that policy's ratio for the scenario: √(mean ratio × p99 ratio) against the better baseline. Absolute early and late
      latencies (second token, seconds) are shown for scale.</p>
      <div class="divkey"><span><i class="b3"></i>>8% better</span><span><i class="b1"></i>1–4% better</span><span><i class="d0"></i>within 1%</span>
      <span><i class="r1"></i>1–4% worse</span><span><i class="r3"></i>>8% worse</span></div>
      <h3>Dev scenarios (what the agents optimised)</h3>
      {scenario_table(pol_cols, "dev")}
      <h3>Held-out scenarios (never shown to an agent)</h3>
      {scenario_table(pol_cols, "test")}
      <p class="note">Late binding wins the mean only in the Azure-code scenarios at 70 req/s; everywhere else early binding is the better baseline.
      The agents' gains concentrate in the bursty, queue-bound Azure code scenarios. Where latency is just prefill plus one decode step
      (conversation trace, rack-mixed placement, P:D 1:3), every policy is within 1%.</p>
    </section>

    {agent_html}

    <section class="exp" id="orchestrator">
      <h2>Orchestrator notes</h2>
      <p>What the orchestrating session did between agents, besides the automatic handoff:</p>
      <ul class="summary-list">
        <li>Read every agent's final code for state a real router could not see; all three passed. The policies do read the configured mean
        background load (<code>cfg</code>), which assumes the operator knows it.</li>
        <li>Fixed a determinism bug before the first agent: transfers were hashed by memory address, so results changed slightly between processes.</li>
        <li>After agent 2, added <code>network.ecmp_salt</code> and switched scoring to average 3 salts; rescored agents 1–2 and wrote a note into the digest.
        That note claimed the reserve-offset effect was "not only lottery"; agent 3 showed it was, and the claim was withdrawn in a second note.</li>
        <li>Agents 1–2 wrote analysis scripts to the session scratchpad instead of their workspace; they were moved into <code>Archive/agent_2/analysis_scripts/</code>.</li>
      </ul>
      {notes_html}
    </section>

    <section id="repro">
      <h2>Reproduce</h2>
      <p><code>.venv/bin/python -m engram.harness status</code> lists the agents; <code>.venv/bin/python -m engram.harness test</code> re-scores the best policy
      on the held-out suite; <code>.venv/bin/python -m experiments.run --set router.policy=engram/best/policy.py</code> runs it on any configuration.
      This page: <code>.venv/bin/python -m engram.make_report</code> (re-runs each agent's final policy once, then caches in
      <code>engram/report_cache.json</code>).</p>
    </section>
    <p class="note">Generated by <code>python -m engram.make_report</code> from <code>engram/Archive/</code>, <code>engram/research_digest.md</code>,
    <code>engram/refs.json</code> and <code>engram/agents_meta.json</code>.</p>
  </main>
</div>
<div id="tip" hidden></div>
<script>{JS}</script>
"""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build())
    tmp = E / ".report_tmp"
    if tmp.exists():
        for f in tmp.glob("*.py"):
            f.unlink()
        tmp.rmdir()
    print("wrote", OUT)


if __name__ == "__main__":
    main()

"""Build reports/validation.html from validation/results/.

  python -m validation.make_report
"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from analysis.make_report import CSS, JS
from sim.config import ROOT

RES = ROOT / "validation" / "results"
OUT = ROOT / "reports" / "validation.html"


def esc(x) -> str:
    return html.escape(str(x))


def read(name):
    with open(RES / name) as fh:
        return list(csv.DictReader(fh))


def pct(a, b):
    return (a - b) / b * 100


def diff_cell(ours, other):
    d = pct(ours, other)
    cls = "ok" if abs(d) <= 10 else "warn-cell" if abs(d) <= 25 else "bad"
    return f'<td class="{cls}">{d:+.0f}%</td>'


SURVEY = [
    # name, authors/venue, P/D disaggregation, KV transfer model, link sharing, Llama-70B on H100, runs here, verdict
    ("SplitwiseSim", "Patel et al., ISCA '24", "yes", "one flow per transfer at a fixed bandwidth; optional 'overlap' = 10× bandwidth",
     "no", "yes (measured vLLM table; same data our simulator uses)", "yes (Python)", "chosen: cross-check of the whole disaggregated pipeline"),
    ("Frontier", "Feng et al., arXiv 2605.21312", "advertised, but stubbed in every public version",
     "latency + size ÷ bandwidth, after prefill", "no",
     "partial (MLP table only; attention taken from Vidur)", "yes (Python, co-located mode only)",
     "chosen: independent check of the compute model (co-located)"),
    ("LLMServingSim 2.0", "Cho et al., ISPASS '26", "yes", "ASTRA-Sim network backend", "yes (topology model)",
     "no (current profiles: RTX PRO 6000, RTX 4090)", "no (needs ASTRA-Sim C++ build with protobuf, or Docker)",
     "best follow-up for a second disaggregation check"),
    ("Vidur", "Agrawal et al., MLSys '24", "no", "none", "no", "yes (operator profiles)", "yes", "co-located only; Frontier builds on it"),
    ("DistServe simulator (simdistserve)", "Zhong et al., OSDI '24", "yes", "assumed fast (intra-node NVLink)", "no",
     "no (OPT-family A100 profiles)", "likely", "placement planner, not a network model"),
    ("TokenSim", "PKU, 2024–26", "yes", "simple bandwidth model", "no", "unclear", "not tried", "less mature"),
    ("APEX+", "Microsoft", "no", "none", "no", "analytical", "not tried", "parallelism planner"),
    ("AIConfigurator", "NVIDIA Dynamo", "yes", "analytical", "no", "yes (analytical)", "not tried",
     "offline config search, not a discrete-event simulator"),
    ("LLMCompass, GenZ, LLM-Viewer", "ISCA '24 / analytical tools", "no", "none", "no", "analytical",
     "not tried", "single-batch hardware models, no request-level serving"),
    ("ASTRA-sim 2.0", "network simulator", "n/a", "packet/flow network", "yes", "n/a", "not tried",
     "network only; LLMServingSim and Frontier embed it"),
]


def build() -> str:
    wl = json.loads((RES / "workloads.json").read_text())
    calib = {r["sim"]: r for r in read("pd_calib.csv")}
    pre = read("compute_prefill.csv")
    dec = read("compute_decode.csv")

    # ---- Part A table
    rows_a = []
    for exp, title in (("conv", "Azure conversation"), ("code", "Azure code")):
        data = read(f"pd_{exp}.csv")
        by = {(r["setting"], r["sim"]): r for r in data}
        settings = list(dict.fromkeys(r["setting"] for r in data))
        for s in settings:
            o, w = by[(s, "ours_late")], by[(s, "splitwise_kv")]
            oe, we = by[(s, "ours_early")], by[(s, "splitwise_overlap")]
            f = lambda r, k: float(r[k])  # noqa: E731
            gap_o = (f(o, "e2e_mean") - f(oe, "e2e_mean")) * 1000
            gap_w = (f(w, "e2e_mean") - f(we, "e2e_mean")) * 1000
            rows_a.append(
                f"<tr><td>{title}</td><td>{s.replace('rps', ' req/s')}</td>"
                f"<td>{f(o, 'ttft_mean'):.3f}</td><td>{f(w, 'ttft_mean'):.3f}</td>{diff_cell(f(o, 'ttft_mean'), f(w, 'ttft_mean'))}"
                f"<td>{f(o, 'ttft_p99'):.2f}</td><td>{f(w, 'ttft_p99'):.2f}</td>{diff_cell(f(o, 'ttft_p99'), f(w, 'ttft_p99'))}"
                f"<td>{f(o, 'post_mean'):.3f}</td><td>{f(w, 'post_mean'):.3f}</td>{diff_cell(f(o, 'post_mean'), f(w, 'post_mean'))}"
                f"<td>{f(o, 'e2e_mean'):.3f}</td><td>{f(w, 'e2e_mean'):.3f}</td>{diff_cell(f(o, 'e2e_mean'), f(w, 'e2e_mean'))}"
                f"<td>{gap_o:.0f} / {gap_w:.0f}</td></tr>")

    def wl_row(exp, title):
        s = next(iter(wl[exp].values()))
        rates = ", ".join(k.replace("rps", "") for k in wl[exp])
        return (f"<tr><td>{title}</td><td>{s['n']:,}</td><td>{s['prompt_p50']:,.0f} / {s['prompt_mean']:,.0f}</td>"
                f"<td>{s['output_p50']:,.0f} / {s['output_mean']:,.0f}</td><td>{rates}</td></tr>")

    calib_rows = "".join(
        f"<tr><td>{esc(lbl)}</td><td>{float(calib[k]['ttft_mean']):.3f}</td><td>{float(calib[k]['post_mean']):.3f}</td>"
        f"<td>{float(calib[k]['e2e_mean']):.3f}</td></tr>"
        for k, lbl in (("ours_late", "Ours, late binding"), ("splitwise_kv", "SplitwiseSim, kv_jsq"),
                       ("ours_early", "Ours, early binding"), ("splitwise_overlap", "SplitwiseSim, overlap_kv_jsq")))

    pre_rows = "".join(
        f"<tr><td>{int(r['prompt']):,}</td><td>{float(r['ours']):.3f}</td><td>{float(r['splitwise']):.3f}</td>"
        f"{diff_cell(float(r['ours']), float(r['splitwise']))}<td>{float(r['frontier']):.3f}</td>"
        f"{diff_cell(float(r['ours']), float(r['frontier']))}</tr>" for r in pre)
    dec_rows = "".join(
        f"<tr><td>{r['batch']}</td><td>{r.get('prompt', '')}</td><td>{float(r['ours']) * 1000:.1f}</td>"
        f"<td>{float(r['splitwise']) * 1000:.1f}</td>{diff_cell(float(r['ours']), float(r['splitwise']))}"
        f"<td>{float(r['frontier']) * 1000:.1f}</td>{diff_cell(float(r['ours']), float(r['frontier']))}</tr>" for r in dec)

    survey = "".join(
        f"<tr{' class=chosen' if v.startswith('chosen') else ''}><td><b>{esc(n)}</b><br><span class=\"sub\">{esc(a)}</span></td>"
        f"<td>{esc(pd)}</td><td>{esc(kv)}</td><td>{esc(sh)}</td><td>{esc(hw)}</td><td>{esc(run)}</td><td>{esc(v)}</td></tr>"
        for n, a, pd, kv, sh, hw, run, v in SURVEY)

    return f"""<title>Simulator Cross-Check</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;600&display=swap">
<style>{CSS}
td.ok {{ color: var(--win-ink); background: var(--win); }}
td.warn-cell {{ background: var(--warn-soft); }}
td.bad {{ background: color-mix(in srgb, var(--series-2) 22%, transparent); }}
tr.chosen td {{ background: var(--accent-soft); }}
table.wrap td, table.wrap th {{ white-space: normal; min-width: 110px; text-align: left; vertical-align: top; }}
table.wrap td:first-child {{ min-width: 150px; }}
ol.steps, ul.plain {{ margin: 0; padding-left: 20px; display: grid; gap: 6px; max-width: 78ch; }}
pre {{ font-family: var(--font-mono); font-size: 12.5px; background: var(--surface); border-radius: 6px; padding: 12px 14px;
  overflow-x: auto; max-width: 100%; margin: 0; }}
</style>
<div class="page">
  <nav class="toc" aria-label="Contents">
    <p class="label">Contents</p>
    <ol>
      <li><a href="#verdict">Verdict</a></li>
      <li><a href="#survey">Which simulators</a></li>
      <li><a href="#setup">Common setup</a></li>
      <li><a href="#pd">A. Disaggregated serving</a></li>
      <li><a href="#compute">B. Compute model</a></li>
      <li><a href="#gaps">What this does not check</a></li>
      <li><a href="#adapt">Adaptations</a></li>
      <li><a href="#repro">Reproduce</a></li>
    </ol>
  </nav>
  <main>
    <header class="intro">
      <p class="eyebrow">6.5820 project · simulator validation (plan §5.4)</p>
      <h1>Cross-check against SplitwiseSim and Frontier</h1>
      <p class="lede">Same model, GPU, cluster and requests in each simulator; differences traced to their cause.</p>
    </header>

    <section id="verdict">
      <h2>Verdict</h2>
      <ul class="summary-list">
        <li><b>Prefill and TTFT agree.</b> Lone-request prefill is within 2% of SplitwiseSim at every prompt length. Frontier, whose numbers come from independent
        operator-level profiles, is 6–16% slower than both for prompts of 1k–8k tokens and equal at 512.
        Under load, mean TTFT agrees with SplitwiseSim within 3% (conversation trace) and 7% (code trace).</li>
        <li><b>KV transfer agrees exactly</b> when links are uncontended: a lone 8,192-token prompt exposes 54 ms in both
        (2.68 GB at 50 GB/s).</li>
        <li><b>Decode is where they differ, and the cause is known.</b> Our decode step follows the measured table
        (29 ms at batch 1, 52 ms at batch 64). SplitwiseSim's lookup returns ~27 ms at any batch size (a key mismatch,
        explained below), so our post-first-token time is 13–62% higher, growing with load. Frontier's step is about
        half of ours because it models kernel time only (CPU overhead off, no H100 overhead profile).</li>
        <li><b>Early vs late binding agree</b> in direction and size when the network is uncontended: a few to
        ~20 ms in favour of early binding, in both simulators.</li>
        <li><b>Not validated:</b> link sharing, oversubscription, background traffic and stale routing. Neither
        baseline models them, and those are what our experiments vary. See <a href="#gaps">what this does not check</a>.</li>
      </ul>
    </section>

    <section id="survey">
      <h2>Which simulators</h2>
      <p class="lede">Ranked by relevance to the question (decode binding time under network contention in
      prefill–decode disaggregation) and by whether a like-for-like run is possible. Highlighted rows are the two used.</p>
      <div class="table-wrap"><table class="wrap"><thead><tr><th>Simulator</th><th>Prefill–decode split</th>
      <th>KV transfer model</th><th>Links shared between transfers</th><th>Llama-70B on H100 data</th>
      <th>Runs here</th><th>Role</th></tr></thead><tbody>{survey}</tbody></table></div>
      <p class="note">Frontier's README lists prefill–decode disaggregation, but in every public version (main at db5a85b,
      branches pre-release-v0.2 to v0.4) <code>_should_trigger_kv_transfer</code> returns False, creating a transfer
      raises "Disaggregated architecture support ... is not included in this release", and the least-outstanding and
      random cluster schedulers reject non-co-located clusters. Its example PDD run completes only in dummy-timing mode,
      without any KV transfer.</p>
    </section>

    <section id="setup">
      <h2>Common setup</h2>
      <dl class="settings">
        <div><dt>Model, GPU</dt><dd><span class="val">Llama-70B (320 KB KV per token), H100, tensor-parallel 4</span></dd></div>
        <div><dt>Cluster</dt><dd><span class="val">4 prefill + 4 decode instances (2 per 8-GPU server)</span>
          <span class="how">Ours: one rack, prefill on servers 0–1, decode on 2–3, every transfer goes instance NIC → leaf → instance NIC.</span></dd></div>
        <div><dt>KV transfer</dt><dd><span class="val">400 Gb/s per transfer, no latency term</span>
          <span class="how">Ours additionally shares a decode NIC between concurrent transfers; the baselines do not.</span></dd></div>
        <div><dt>Background, staleness</dt><dd><span class="val">none; the router sees live state</span></dd></div>
        <div><dt>Prompt range</dt><dd><span class="val">≤ 8,192 tokens</span>
          <span class="how">The range all three have measured data for. Frontier's random forests cannot extrapolate beyond it.</span></dd></div>
        <div><dt>Metrics</dt><dd><span class="val">TTFT, post-first-token time (= end-to-end − TTFT), end-to-end</span>
          <span class="how">Computed the same way from each simulator's per-request times. Second-token latency is not reported
          by the baselines.</span></dd></div>
      </dl>
      <div class="table-wrap"><table class="num"><thead><tr><th>Workload</th><th>Requests</th><th>Prompt p50 / mean</th>
      <th>Output p50 / mean</th><th>Arrival rates (req/s)</th></tr></thead>
      <tbody>{wl_row("conv", "Azure 2023 conversation")}{wl_row("code", "Azure 2023 code")}</tbody></table></div>
      <p class="note">First 1,000 requests of each trace with prompts ≤ 8,192 tokens, timestamps rescaled to the target rate.</p>
    </section>

    <section id="pd">
      <h2>A. Disaggregated serving: ours vs SplitwiseSim</h2>
      <p class="lede">Our late binding pairs with SplitwiseSim's <code>kv_jsq</code> (KV sent after prefill), our early
      binding with <code>overlap_kv_jsq</code> (layer overlap modelled as 10× bandwidth). SplitwiseSim picks both instances
      on arrival by shortest queue.</p>
      <h3>One request at a time</h3>
      <p class="note">Five requests (prompts 512 to 8,192, 16 output tokens) 30 s apart: no queueing. Means in seconds.</p>
      <div class="table-wrap"><table class="num"><thead><tr><th>Simulator</th><th>TTFT</th><th>Post-first-token</th>
      <th>End-to-end</th></tr></thead><tbody>{calib_rows}</tbody></table></div>
      <p class="note">TTFT differs by 2% (SplitwiseSim takes medians of the measurements, we take means). The 0.04 s
      post-first-token gap is 15 decode steps × 2.7 ms (29.4 vs 26.7 ms per step).</p>
      <h3>Under load (seconds; difference = ours vs SplitwiseSim)</h3>
      <div class="table-wrap"><table class="num"><thead><tr><th>Trace</th><th>Rate</th>
      <th>TTFT mean<br><span class="sub">ours</span></th><th><span class="sub">SW</span></th><th>Δ</th>
      <th>TTFT p99<br><span class="sub">ours</span></th><th><span class="sub">SW</span></th><th>Δ</th>
      <th>Post-first mean<br><span class="sub">ours</span></th><th><span class="sub">SW</span></th><th>Δ</th>
      <th>E2E mean<br><span class="sub">ours</span></th><th><span class="sub">SW</span></th><th>Δ</th>
      <th>Late − early, E2E<br><span class="sub">ms, ours / SW</span></th></tr></thead><tbody>{''.join(rows_a)}</tbody></table></div>
      <p class="note">Green: within 10%; yellow: 10–25%; orange: more than 25%.</p>
      <h3>Why they differ</h3>
      <ul class="plain">
        <li><b>Decode step time (post-first-token, conversation trace).</b> SplitwiseSim's decode predictor interpolates
        token time over <i>prompt × batch</i> tokens, the x-axis of its profiling rows, but at run time it passes the
        number of decoding requests. Real batch sizes (1–64) fall below the smallest x in the table (128), so it
        extrapolates and returns 26.7–27.5 ms for every batch size. Its own measurements say 29 ms at batch 1 and 52 ms at
        batch 64, which is what our model uses. The conversation trace's long outputs (mean 247 tokens) keep decode
        batches large, so the gap grows with load: +18% at 4 req/s, +62% at 16 req/s.</li>
        <li><b>TTFT tail (code trace).</b> Our p99 TTFT is 14% lower at 4 req/s and about 33% lower at 8–12 req/s. SplitwiseSim's join-shortest-queue
        counts queued requests; our prefill dispatch estimates queued work in tokens, which balances bursts of long
        prompts better. Mean TTFT still agrees within 7%.</li>
        <li><b>Early vs late.</b> With 400 Gb/s and no sharing, the transfer a late binding exposes is 5–55 ms, and
        both simulators show early binding ahead by that order. SplitwiseSim's overlap mode still exposes 10% of the
        transfer by construction; ours exposes none when bandwidth exceeds the KV production rate.</li>
      </ul>
    </section>

    <section id="compute">
      <h2>B. Compute model: ours vs SplitwiseSim vs Frontier</h2>
      <p class="lede">Frontier runs co-located here (one TP-4 replica), so this checks only per-step compute, which every
      latency in our experiments is built on.</p>
      <h3>Prefill time of a lone request (seconds)</h3>
      <div class="table-wrap"><table class="num"><thead><tr><th>Prompt (tokens)</th><th>Ours</th><th>SplitwiseSim</th>
      <th>Δ</th><th>Frontier</th><th>Δ</th></tr></thead><tbody>{pre_rows}</tbody></table></div>
      <p class="note">Ours and SplitwiseSim read the same measured vLLM table (ours averages repeats, SplitwiseSim takes the
      median). Frontier sums per-operator predictions trained on Vidur's profiles and runs prompts over 4,096 tokens
      as two chunks.</p>
      <h3>Decode time per output token (ms)</h3>
      <div class="table-wrap"><table class="num"><thead><tr><th>Batch</th><th>Prompt</th><th>Ours</th><th>SplitwiseSim</th>
      <th>Δ</th><th>Frontier</th><th>Δ</th></tr></thead><tbody>{dec_rows}</tbody></table></div>
      <p class="note">B requests arrive together with 256 output tokens; prompts shrink at large B so all prefills fit in
      one 4,096-token step (Vidur has no profiles for batches that mix prefill and decode). Ours: our decode-step model at
      that batch and average context. SplitwiseSim: per-token time minus the KV transfer; its scheduler splits the batch
      over two decode instances. Frontier's numbers exclude CPU and framework overhead (it skips CPU-overhead modelling
      by default and ships no H100 overhead profile), so they are closer to raw kernel time. A 70B model at TP 4 reads
      35 GB of weights per GPU per step, about 10 ms at H100 bandwidth, which bounds any decode step from below.</p>
    </section>

    <section id="gaps">
      <h2>What this does not check</h2>
      <ul class="plain">
        <li><b>Link sharing, oversubscription, background traffic.</b> Both baselines give every transfer a private,
        fixed-bandwidth link. Our max-min sharing is checked only by our own unit tests (tests/test_network.py) and the
        closed-form model (tests/test_math_model.py). LLMServingSim 2.0's ASTRA-Sim backend is the candidate for an
        external check.</li>
        <li><b>Stale router views and binding policy logic.</b> No baseline has a router with delayed information.</li>
        <li><b>Prompts over 8,192 tokens.</b> The Mooncake sweeps use them; beyond 8k our prefill is extrapolated
        (quadratic fit), and neither baseline has data there either.</li>
        <li><b>Our decode model at large batches.</b> Up to batch 32 its growth (+26% from batch 1) is close to
        Frontier's (+18%). The batch-64 point then jumps to 52 ms, which comes straight from the measured table and looks
        anomalous: in the same table TP = 4 is slower than TP = 2 at batch 64 (52 vs 42 ms). Our model extrapolates
        linearly past 64 from that point, so decode at very large batches is probably overstated.</li>
        <li><b>Absolute decode speed.</b> The three simulators span 15–52 ms per step depending on overheads and batch.
        Our relative comparisons of binding policies share the same decode model, but absolute second-token and
        end-to-end numbers inherit its 2023-vLLM overheads.</li>
      </ul>
    </section>

    <section id="adapt">
      <h2>Adaptations made to the baselines</h2>
      <p class="lede">All are added files or runner settings; no baseline source file was edited.</p>
      <ul class="plain">
        <li><b>SplitwiseSim KV size.</b> It computes KV as 2 × tokens × hidden_size × layers × 2 bytes, ignoring
        grouped-query attention: 2.6 MB per token for Llama-2-70B, 8× the real 320 KB. An added architecture file keeps
        the name <code>llama2-70b</code> (so timing lookups are unchanged) with <code>hidden_size: 1024</code>
        (8 KV heads × 128), which gives exactly 320 KB. hidden_size is used for nothing else.</li>
        <li><b>SplitwiseSim schedulers.</b> Copies of its <code>KVJSQScheduler</code> and <code>OverlapKVJSQScheduler</code>
        configs with decode on H100 (stock: A100) and 400 Gb/s (it takes GiB/s: 46.57).</li>
        <li><b>SplitwiseSim launcher.</b> A copy of its top-level config without the Ray cluster block. Arrivals shifted by
        +1 s because its instances finish starting just after t = 0.</li>
        <li><b>Frontier profiles.</b> Frontier ships only a Vidur-format <code>mlp.csv</code> for Llama-2-70B on H100.
        Vidur's <code>attention.csv</code> for the same model and GPU was downloaded, and both were converted to
        Frontier's legacy-compatible schema (<code>validation/frontier_convert_vidur.py</code>): metadata columns copied
        from Frontier's own smoke-test datasets, per-row sequence fields derived from batch / chunk / context,
        <code>attn_kv_cache_save</code> set to 0 (Vidur does not time it separately), precision labelled BF16 (measured
        in FP16, same width).</li>
        <li><b>Frontier limits.</b> <code>max_model_len</code> raised to 16,384 (Llama-2's own limit is 4,096; the cost model
        does not depend on it). Chunked prefill at 4,096 tokens to stay inside the profiled range.</li>
      </ul>
    </section>

    <section id="repro">
      <h2>Reproduce</h2>
      <pre>git clone https://github.com/Mutinifni/splitwise-sim external/splitwise-sim   # 8f99e7d
git clone https://github.com/NetX-lab/Frontier external/Frontier               # db5a85b
# environments (see validation/run_*.py for versions), then:
curl -o external/Frontier/data/profiling/compute/h100/meta-llama/Llama-2-70b-hf/attention.csv \\
  https://raw.githubusercontent.com/microsoft/vidur/main/data/profiling/compute/h100/meta-llama/Llama-2-70b-hf/attention.csv
python validation/frontier_convert_vidur.py external/Frontier
python -m validation.compare          # ~30 min; Frontier trains its predictors on first use
python -m validation.make_report</pre>
    </section>
  </main>
</div>
<div id="tip" hidden></div>
<script>{JS}</script>
"""


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build())
    print("wrote", OUT)


if __name__ == "__main__":
    main()

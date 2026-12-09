# Early vs. late decode binding in disaggregated LLM serving

A flow-level, discrete-event simulator for the question in
[paper/main.tex](paper/main.tex): when should the router bind a request to a
decode instance? Early, on arrival, with layer-wise KV streaming during
prefill; or late, after prefill, using fresher congestion information? The
design follows [SIMULATOR_PLAN.md](SIMULATOR_PLAN.md).

## Setup

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
data/download.sh                       # traces + SplitwiseSim profiling table
.venv/bin/python experiments/build_profiles.py   # (tables are already committed)
```

## Running

```bash
.venv/bin/python -m pytest                                   # network + math-model checks
.venv/bin/python -m experiments.run --set router.policy=early network.oversubscription=4
.venv/bin/python -m experiments.sweep configs/sweep_oversub_bg.yaml
.venv/bin/python -m analysis.plot_sweep results/oversub_bg/summary.csv \
    --x network.oversubscription --y background.load
.venv/bin/python -m analysis.math_model                      # plan §4 curves, crossover, memory-time table
.venv/bin/python -m experiments.batch configs/final/*.yaml   # all follow-up experiments at once
.venv/bin/python -m analysis.final_report                    # -> reports/final_experiments.html
```

`experiments.batch` runs several experiment files on one shared pool: half the
cores by default, at the lowest CPU priority. Identical configurations run
once, and finished runs are cached in `results/final/cache.jsonl`, so an
interrupted batch resumes where it stopped. Each experiment in
[configs/final/](configs/final/) states the question it answers. Replicates are
seeds plus disjoint trace windows (`workload.skip`).

`experiments.run` writes `results/<name>/requests.csv` (one row per request:
arrival, prefill start/end, transfer start/end, first/second token, instances,
rho estimate) and `summary.json` (mean/p50/p99 TTFT, second-token latency,
exposed transfer time, utilisations, ...). Sweeps write one
`results/<sweep>/summary.csv` row per grid point.

Every knob is documented in [configs/default.yaml](configs/default.yaml);
override any of them with `--set dotted.key=value` or in a sweep's `grid`.

## Layout (plan §7)

| File | Plan section | What it does |
|---|---|---|
| [sim/engine.py](sim/engine.py) | 3.1 | Event queue and main loop |
| [sim/workload.py](sim/workload.py) | 3.2 | Mooncake / Azure 2023 loaders, synthetic generator, rate scaling |
| [sim/topology.py](sim/topology.py) | 3.3 | Servers, racks, leaf–spine links, ECMP path lookup |
| [sim/network.py](sim/network.py) | 3.4, 3.7 | Flows, max-min water-filling, layer-wise streaming flows |
| [sim/background.py](sim/background.py) | 3.5 | On/off background traffic on the core |
| [sim/profiles.py](sim/profiles.py) | 3.6, 3.8 | Prefill / decode timing tables |
| [sim/instances.py](sim/instances.py) | 3.6, 3.8 | Prefill queues + batching, decode memory + continuous batching |
| [sim/router.py](sim/router.py) | 3.9 | Stale snapshots, bandwidth and decode-cost estimates |
| [sim/policies/](sim/policies/) | 3.10 | `early`, `late`, `threshold`, `jit` (prefill start), `deadline` (latest start that hides the transfer), `deadline_mem` (deadline, only into free decode memory, else late) behind one interface |
| [sim/metrics.py](sim/metrics.py) | 3.11 | Per-request CSV, run summaries |
| [sim/system.py](sim/system.py) | 3 | Wires it all together; request lifecycle |
| [analysis/math_model.py](analysis/math_model.py) | 4 | Closed-form model: late-vs-early crossover ([plot](reports/figures/math_model.png)); decode memory-time per policy and per trace ([plot](reports/figures/memory_time.png)) |
| [tests/](tests/) | 5.1, 5.2 | Network unit tests, simulator vs. closed form (latency and decode memory-time), router accounting, deadline binding |

## Decisions taken on the plan's open questions (§9)

1. **Own simulator** in Python; timing data borrowed, not the code.
2. **rho per request**: router's estimated path bandwidth at bind time ÷
   (KV bytes / prefill time). Reported as `rho_est_*`.
3. **NICs**: a KV transfer uses `kv_nics_per_instance` (default 1 × 400G).
   The fabric is sized from `nics_per_server` (default 8, one per GPU);
   oversubscription is relative to that.
4. **Topology**: 4 servers per rack (4 racks), 4 spines.
5. **Prefill batching**: by default, queued prompts batched whole up to 8192
   tokens. Set `instances.prefill_chunk_tokens` (e.g. 2048) for chunked
   prefill: every step is a token budget filled first-come-first-served, long
   prompts are split across steps, and KV is produced chunk by chunk.
6. **First token** comes straight from prefill; the second needs the KV at
   the decode instance and one decode iteration.

Other modelling choices worth knowing:

* **Timing data**: SplitwiseSim's measured vLLM numbers for Llama-2-70B on
  H100, TP=4 (same KV layout as Llama-3.1-70B). Prefill beyond 8k tokens is
  extrapolated with a quadratic fit; decode adds a memory-bandwidth term for
  context beyond the measured ~640 tokens.
* **Streaming** is a fluid: KV appears at a constant rate within each
  prefill step (one step for whole prompts, one per chunk otherwise). This
  ignores the last layer's tail (≤1/80 of a step).
* **Chunked prefill cost** uses the smooth fit of the timing table: about
  21 ms fixed per forward pass, a per-token term, and attention over each
  chunk's context. Splitting a prompt into k chunks costs (k−1) × 21 ms extra.
  The fit is +11–14% above the table for 0.5–2k-token prompts, so compare
  chunked runs against whole-prompt runs with `profile.prefill_model: fit`.
* **Decode memory** must be reserved before KV moves. Early binding reserves
  it on arrival, so memory is held through prefill queueing and prefill.
* **Background traffic** stays on the leaf–spine core, is rate-limited
  (not elastic), and is spread over all spines. The carried load is reported
  as `bg_carried_load`.
* **Router**: it sees link and decode state through a snapshot refreshed every
  `staleness_s`, and remembers its own bindings until the next refresh.
  Prefill dispatch uses exact queue state, because the router owns it. Early
  and late binding use the same decode-scoring function; only the timing and
  the overlap credit differ.
* Requests whose prompt + output exceed one decode instance's KV memory are
  dropped at load time; output length is clamped to at least 2.

## Status against the plan

Done: §3.1–3.11 (except the optional migration policy), §4, §5.1, §5.2, the
sweep and plotting tooling for §6, and the follow-up batch: 11 experiments,
1,094 runs, written up in
[reports/final_experiments.html](reports/final_experiments.html).

Added beyond the plan: the `jit`, `deadline` and `deadline_mem` policies; the
decode memory-time model in `analysis/math_model.py`; and router accounting
for streaming transfers that are committed but not started.

Main results (details and confidence intervals in the report):

* Where decode memory is plentiful, early binding beats late by 8–46% on
  second-token latency, even when the transfer cannot keep up with prefill
  (rho well below 1). The original hypothesis (early wins only while rho ≥ 1)
  does not hold, and a rho-threshold rule is slower than plain early.
* Early binding's cost is decode memory: it reserves KV memory through
  prefill queueing and prefill. When memory is tight, late beats early by up
  to 35%, and early needs twice the decode memory to stay within 10% of the
  best.
* `deadline_mem` streams from prefill end minus 1.5 estimated transfer times,
  but only into free decode memory; otherwise it binds late. In 32 settings
  it beats the better of early and late in 11, ties in 17, and is behind in 4
  (by at most 3.3%). It beats both by up to 21% where memory is tight.

Not done:

* **Early + migrate** (Llumnix-style) policy, which the plan marks optional.
* **§5.3/5.4**: reproducing DistServe / NetKV / ObjectCache trends and
  cross-checking against LLMServingSim 2.0. The network model is flow-level
  max-min fairness, with no congestion control, incast or PFC; a packet-level
  spot check is the main missing validation.
* **Fitting the threshold rule** (§6, week 6) is superseded. No rho threshold
  separates the early and late wins; decode memory pressure does.
* **Newer inputs**: the Azure 2024 week-long traces, Mooncake's tool-agent
  trace, and timing for current engines and MLA-sized KV caches.

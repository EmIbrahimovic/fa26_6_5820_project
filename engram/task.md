# Task: design a decode-binding policy for disaggregated LLM serving

## The system

A router serves Llama-3.1-70B on 128 H100s (32 tensor-parallel-4 instances,
2 per server, 4 servers per rack, leaf–spine fabric). Instances are either
**prefill** or **decode**. Each request is prefilled on a prefill instance
(which produces its first token and its KV cache, ~320 KB per prompt token)
and then decoded on a decode instance, so its KV cache has to cross the
network.

The router must **bind** each request to a decode instance, and choose
**when**:

* **Early** (on arrival): the prefill instance streams each layer's KV to
  the decode instance while prefill is still running, hiding transfer time
  behind compute. But the choice uses information that is stale by the time
  bytes move, and decode memory is reserved from arrival, through prefill
  queueing and prefill.
* **Late** (after prefill): the choice uses the freshest view, but the whole
  KV cache is sent after prefill, so its transfer time is exposed.

The project hypothesis was that early binding wins iff the path drains KV at
least as fast as prefill produces it (rho >= 1). Earlier sweeps
(reports/experiments.html) found early binding wins almost everywhere, even
at median rho << 1, and late binding wins only on the bursty Azure code
trace at high load and heavy oversubscription. The existing threshold rule
(bind early iff estimated rho >= 1) is often worse than plain early binding.

**Your job:** write a policy that gets lower second-token latency (mean and
p99) than both early and late binding across the scenario suite. Second-token
latency (arrival → second token) is where binding shows up: the first token
comes from prefill, the second needs the KV at the decode instance plus one
decode step.

## What you write

`engram/workspace/new_algorithm.py` defines one class `NewPolicy(Policy)`
(`from sim.policies.base import Policy`). The simulator calls:

| Hook | When | Return |
|---|---|---|
| `choose_prefill(req)` | on arrival, first | a `PrefillInstance` from `self.sim.prefill` (default: least estimated finish time) |
| `on_arrival(req, view)` | on arrival, after prefill choice | a `DecodeInstance` to bind early, or `None` to defer |
| `on_prefill_done(req, view)` | after prefill, only if not yet bound | a `DecodeInstance` (must not be `None`) |

Call `self._record(req, bw, span)` when you bind, so the run records your
rho estimate. Set `req.est_span` before binding early (the simulator uses it
for the expected stream rate). Start from `engram/initial_program.py`; read
`sim/policies/base.py`, `sim/policies/*.py`, `sim/router.py` and
`sim/system.py` for the exact semantics.

You may keep state on the policy object (e.g. per-instance counters,
estimates you update from what the router observes, learned parameters), read the
current time from `self.sim.engine.now`, and write your own
decode-scoring function instead of `router.best_decode`.

### What the router may see (enforced by a source check, and audited)

Allowed:
* `view` (a snapshot refreshed every `router.staleness_s`): `view.used`,
  `view.nflows` per link, `view.dec_reserved`, `view.dec_waiting`,
  `view.dec_batch`, `view.dec_ctx` per decode instance, `view.time`, plus the
  router's own bindings since the snapshot (`view.local_*`).
* Router helpers: `self.router.path_bw`, `decode_cost`, `best_decode`,
  `_est_links`, `_link_est`, `staleness`.
* Exact prefill-side state (the router dispatches prefill itself):
  `self.sim.prefill`, `p.est_finish(...)`, `p.est_span(...)`, `self.prefill_span(req)`.
* The timing model `self.sim.perf` (`kv_bytes`, `prefill_time`,
  `decode_iter_time`, ...), static topology (`self.sim.topo.path_kind`,
  `rack_of`, `server_of`, `n_spines`), `self.sim.decode` for identity and
  static fields (`idx`, `inst`, `capacity`), the config `self.cfg`.
* Request fields known at arrival: `req.id`, `req.arrival`, `req.prompt_tokens`,
  `req.prefill_inst` (after prefill choice).

Not allowed: live link/flow state (`sim.net`, `topo.links`, `.flows`, ...),
live decode-instance state (`.batch`, `.waiting`, `.reserved`, ...),
`req.output_tokens` (unknown to the router), future timestamps, the trace
(`sim.requests`), file or process I/O. `run_simulation` rejects code that
touches these. Do not work around the check (no `getattr` with strings, no
reaching through other objects): a policy that does is invalid even if it
scores well. Do not edit anything outside `engram/workspace/`.

## How it is scored

```
.venv/bin/python -m engram.run_simulation engram/workspace/new_algorithm.py
.venv/bin/python -m engram.run_simulation engram/workspace/new_algorithm.py --only code_70rps_oversub8 mc_oversub8_bg60   # quick check
```

It runs the 9 scenarios in `engram/scenarios.yaml`, each under 3 ECMP hash
salts (metrics averaged over salts), in parallel (~20–40 s),
and records `engram/workspace/experiments/exp_NNN/`. Per scenario:

```
ratio = sqrt( mean / min(early_mean, late_mean)  *  p99 / min(early_p99, late_p99) )
score = geometric mean of ratio over scenarios     (lower is better)
```

1.0 = as good as the better of early and late in every scenario on mean and
p99. Reference scores: early ≈ 1.018, late ≈ 1.145, threshold ≈ 1.078 (printed
on every run). Any request left without a second token, a crash or a timeout
scores inf. Results are deterministic (fixed seeds), but the queueing
system is chaotic: reordering ties alone moved one scenario's mean by 0.4%.
Treat score changes under ~1% as noise unless you can explain them, and
expect constants tuned to the dev scenarios not to generalise: prefer mechanisms you
can explain over constants tuned to one scenario. The harness also scores
the final policy on scenarios you do not see.

Per-request CSVs (salt 0 only) in `exp_NNN/results/requests/<scenario>.csv` have arrival,
prefill start/end, transfer start/end, first/second token, bind mode and
time, instances, rho estimate, exposed time. Use them to find which requests
lose and why.

## Scenarios (engram/scenarios.yaml)

| Scenario | What it stresses | Better baseline |
|---|---|---|
| mc_oversub8_bg60 | Mooncake long prompts, 8:1, 60% background | early, by a lot |
| code_70rps_oversub8 | bursty Azure code trace at high load, 8:1 | late (mean) |
| code_40rps_oversub4 | same trace, moderate load | early, narrowly |
| code_70rps_chunk2048 | chunked prefill, high load | late |
| conv_bursty_bg_stale | conversation trace, bursty background, 100 ms stale view | early |
| mc_rackmixed_oversub4 | same-rack decode targets exist | early, narrowly |
| synth_long_poisson | smooth arrivals, ~8k prompts, 16 output tokens | early |
| code_flowcap10 | 10 Gb/s per-transfer cap (rho << 1) | early |
| pd_1to3_stale1s | P:D 1:3, 1 s stale view, bursty background | early, narrowly |

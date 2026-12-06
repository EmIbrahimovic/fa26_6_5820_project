# Engram harness for binding-policy design

An adaptation of the agent harness in *Improving Coherence and Persistence
in Agentic AI for System Optimization* (Karimi, Noorbakhsh, Alizadeh,
Balakrishnan; CAIS '26, [doi:10.1145/3786335.3813138](https://doi.org/10.1145/3786335.3813138),
[arXiv:2603.21321](https://arxiv.org/abs/2603.21321)) to this project's
second goal: propose a new decode-binding policy.

A sequence of LLM agents designs the router's binding policy. Each agent
starts with a fresh context, reads the **Research Digest** (compact
summaries from earlier agents) and, on demand, the **Archive** (their code
snapshots, scores, per-request results and notes). It runs a
hypothesize → implement → experiment → analyze loop against the simulator,
then ends with a structured "Summary for Next Agent" that the harness
appends to the digest.

| Paper (Fig. 2–3, Fig. 25) | Here |
|---|---|
| task-specific files, `initial_program.py` | [task.md](task.md), [initial_program.py](initial_program.py) (threshold policy) |
| `new_algorithm.py` (agent's working file) | `workspace/new_algorithm.py` |
| `run_simulation` tool / playground | [run_simulation.py](run_simulation.py), [playground.py](playground.py): 9 scenarios in [scenarios.yaml](scenarios.yaml), run in parallel |
| `experiments/exp_NNN/{snapshot.py, score.txt, results/}` | same, under `workspace/experiments/` |
| `/research_digest.md` (read-only) | [research_digest.md](research_digest.md) (made read-only while an agent runs) |
| `/Archive/agent_N/` (read-only) | `Archive/agent_N/` incl. `notes.md` and `console.log` (final message) |
| agent system prompt with lifecycle + Struggle Protocol | [system_prompt.md](system_prompt.md) |
| handoff | [harness.py](harness.py) `prepare` / `finalize` / `run` |

Additions beyond the paper:

* **Score** (lower is better): geometric mean over scenarios of
  sqrt(mean/best-baseline-mean × p99/best-baseline-p99), where the baseline is
  the better of early and late binding per scenario and metric. 1.0 = as good
  as the better baseline everywhere.
* **Visibility check**: the policy may only use what a router can know (the
  stale view, its own estimates, prefill state it dispatches, prompt length).
  `run_simulation` rejects source that touches live network or decode
  state, output length, or the trace.
* **Held-out suite** ([scenarios_test.yaml](scenarios_test.yaml)): other trace
  slices and seed, plus three unseen settings. Agents never see it. The
  harness scores every new best policy on it (`best/meta.json`, `runs.csv`).
* **Tamper check**: protected files (simulator, scenarios, harness) are
  content-hashed before and after each agent; a change is flagged in the
  digest and disqualifies that agent's best.

## Running

```bash
.venv/bin/python -m engram.harness refs          # baselines (cached in refs.json)
.venv/bin/python -m engram.harness run --agents 5   # automatic loop via `claude -p`
.venv/bin/python -m engram.harness status
.venv/bin/python -m engram.harness test          # held-out score of engram/best/policy.py
```

Manual / other runtimes: `prepare` writes `workspace/prompt.md`; give that
prompt to a fresh agent working in the repo root; save its final message
and call `finalize --response <file>`.

The best policy runs anywhere a policy name is accepted:
`.venv/bin/python -m experiments.run --set router.policy=engram/best/policy.py`.

## Results so far (3 agents, 2026-12-06)

All scores use the 3-salt scoring (lower is better; 1.0 = the better of early and late in every scenario).
Agents 1–2 ran under single-salt scoring and were rescored afterwards, so `runs.csv` rows 1–2 show the old numbers.
"Held-out" is [scenarios_test.yaml](scenarios_test.yaml), which no agent saw.
The RES_OFF=0 column re-runs the same policy with its reserved prefill set shifted by one index: a harmless permutation that draws different ECMP hashes, used as a second noise sample.

| Policy | Dev | Held-out | Held-out, RES_OFF=0 |
|---|---|---|---|
| late binding | 1.145 | 1.183 | |
| threshold (rho ≥ 1) | 1.078 | 1.104 | |
| early binding | 1.018 | 1.003 | |
| Agent 1: always early + commitment-aware decode choice | 0.980 | 0.983 | (n/a) |
| Agent 2: + small-prompt prefill reserve | 0.956 | 0.967 | 0.979 |
| Agent 3: + cross-rack tie-break, tighter reserve under network backlog (`best/policy.py`) | 0.940 | 0.959 | 0.970 |

What the agents found (details in [research_digest.md](research_digest.md)):

1. **Early binding's losses come from forgetting commitments, not from binding time.**
   Requests bound early but still queued for prefill have no flows yet, so neither the stale view nor `view.local_*` sees them.
   Decode choices then herd onto one rack.
   For example, in chunk2048 early binding sent 354 vs 666 GB of KV to the two decode racks; late binding sent 520 vs 500.
   With the router keeping a fluid queue of its own committed KV per resource, early binding beats late binding in every dev scenario (`frac_early` = 1.0).
   The rho ≥ 1 threshold never helps.
2. **Once binding is fixed, prefill queueing is the main remaining lever.**
   Two of 16 prefill instances are reserved for prompts in the bottom ~6% of recent prefill work, with a work-conserving spill rule.
   This cuts small prompts' queueing from about 1.5 s to about 0.1 s.
   It trades mean against p99 at about 1:1 where prefill is the bottleneck.
   Where the network is the bottleneck, the trade is better: tightening the reserve while the source uplinks are backlogged cut code_70 by 3–6% and chunk2048 by 1–3%.
3. **Noise.** About 15 huge transfers set p99 in the Mooncake and high-load code scenarios.
   Which spine the hash puts them on moves single scenarios by ±3–10%, even averaged over 3 salts.
   Placement changes need a second hash draw before they count as evidence.

Open leads: replace the FIFO virtual queue with a processor-sharing delay estimate (the FIFO model predicts ~3.5 s for every size, against 0.85 s actual for small transfers and 7.9 s for big ones); stop the reserve wasting capacity on long-prompt workloads.

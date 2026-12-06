# Agent 1 lab notebook

MY PLAN: I will try **commitment-aware decode selection (fluid virtual queues per network resource)**,
mostly with early binding, because the per-request CSVs show early binding loses in the
code_70rps_* scenarios mainly through *destination-rack imbalance*: early bindings whose flows have
not started yet (requests sitting in a ~3 s prefill queue) are invisible in the view (view.nflows /
view.used only see started flows; view.local_* is forgotten at the next 10 ms snapshot), so the
router herds onto one decode rack. Late binding sees the flows and stays balanced.
This is: [x] First attempt (no previous agent)

## Reference runs (copies of built-in policies, for request CSVs only)
- exp_001: threshold baseline (new_algorithm.py = initial_program.py) score 1.079441
- exp_002: ref_early.py (plain early) score 1.017226
- exp_003: ref_late.py (plain late) score 1.148728

## Diagnosis (exp_002 early vs exp_003 late)
code_70rps_oversub8: TTFT identical (prefill queue 2.95 s); difference is all transfer:
early transfer duration 4.06 s vs late 2.89 s; exposed 3.38 vs 2.89. Losses concentrated on
prompts >= 1024 tokens during bursts.
KV GB per destination rack (racks 2,3): early 440/580, late 508/512.
code_70rps_chunk2048: early 354/666 (!), late 520/500. Per-decode-instance GB early 36..97, late 52..74.
Late also sustains higher aggregate throughput at the end of the burst (finishes busy period ~3 s earlier).
=> the bottleneck in the late-winning scenarios is the destination rack downlink being overloaded
by stale/forgetful early choices, not the binding time per se.

## Runs
- exp_004: score 0.977479 — commitment-aware fluid-VQ decode selection, always early.
  (1) prev best (early ref) 1.017226 -> 0.977479, improvement -0.039747 (vs threshold baseline -0.101962).
  (2) ran OK, no rejection.
  (3) per scenario: mc_oversub8_bg60 0.942 (p99 26.6 vs 30.1), code_70rps_oversub8 0.942, code_40rps 0.940,
      chunk2048 0.971, conv 1.004, rackmixed 0.999, synth 1.003, flowcap 0.999, pd 1.000.
  (4) dst-rack balance fixed (code_70: 505/515; chunk: 509/511). Remaining: synth/mc are saturated at the
      *source* rack uplinks (synth ~20 GB/s = 2 x 25 x (1-0.6)); spine-level ECMP imbalance remains
      (mc (1,0)=330 vs (1,3)=177 GB) but the router cannot know the ECMP hash (not legit to use).
      conv/pd/flowcap/rackmixed have ~0 exposure: nothing left for binding there (latency = TTFT + 1 decode step).
- exp_005: score 0.986679 — + network-aware prefill choice (min est. KV arrival time over prefill instances).
  (1) 0.977479 -> 0.986679 (+0.009200, worse). (2) OK.
  (3) synth improved 1.003->0.959 (mean 3.89->3.74), but mc 0.942->0.981 (queue 0.125->0.241, exposure also up)
      and code_70 0.942->0.996 (p99 18.05->19.78).
  (4) TTFT traded for an imagined network gain in mc. Suspect: VQ dumps a request's whole KV at prefill start;
      mc has 70k-120k-token prompts (23-40 GB, prefill 20-45 s) whose KV actually trickles at ~1 GB/s, so the
      VQ shows their racks as seconds-backlogged and steers prefill/decode away wrongly.
- exp_006: score 0.989761 — prefill net-awareness only among instances within 1% of best est_finish.
  mc 1.001 (p99 29.4), synth 1.015 (p99 12.05), code_70 0.961. Worse. NOTE: mc p99 is set by ~6 huge prompts
  (70k-120k tokens) whose exposure ranges 0.4-18 s depending on ECMP spine luck -> p99 is very noisy (+-10%).
  Decision: revert prefill awareness; fix the VQ inflow model first (bytes enter at production rate over the
  prefill span instead of all at once), then retest.
- exp_007: score 0.979731 — VQ inflow model: committed bytes enter at production rate over [prefill start, +span].
  No prefill awareness (same as exp_004 otherwise). (1) 0.977479 -> 0.979731 (+0.002, noise level). (2) OK.
  (3) mc 0.942->0.901 (p99 26.6->23.8), code_70 0.942->0.986 (p99 18.05->19.61, mean 6.00->6.05), others ~same.
  (4) Swings are p99-driven in the two scenarios whose p99 is set by a handful of requests: treat as noise.
  Keeping the inflow model: it is the more faithful model and is needed for the prefill-aware idea.
- exp_008: score 0.984353 — VQ inflow model + full network-aware prefill choice (retest of exp_005 idea).
  (1) 0.979731 (exp_007) -> 0.984353 (+0.0046, worse). chunk2048 0.980->1.024, synth no gain (0.996), mc 0.915.
  (4) Third failed attempt at network-aware prefill placement -> abandon (STRUGGLE PROTOCOL: same approach 3x).
  Hypothesis: the src-rack uplink is saturated on *both* source racks in these scenarios, so moving a prompt
  between source racks buys nothing, while the VQ (which cannot see ECMP spine imbalance or bg squeezing)
  is not accurate enough to justify any TTFT trade.

## Where is the remaining headroom? (analysis after exp_008)
- conv / pd / flowcap / rackmixed: exposure ~0 (or floor set by the 10 Gb/s per-flow cap); latency =
  TTFT + one decode iteration (~0.04-0.05 s; decode table is flat below batch 32). Binding cannot help here.
- code_* and pd: prefill queueing is 1.7-3.7 s of the latency. Default prefill choice estimates an instance's
  wait as prefill_time(all queued tokens) as ONE prompt (quadratic extrapolation beyond 8192 tokens), although
  the instance actually runs batches of <= 8192 tokens. Next: exact simulation of the FIFO batching for the
  wait estimate (router dispatches prefill itself, so queue contents are legitimately known).
- exp_009: score 0.993377 — + exact FIFO-batching replay for prefill wait/span estimate (choose_prefill + start/span).
  (1) 0.979731 (exp_007) -> 0.993377 (+0.0136, worse) BUT: (3) the whole change is mc (0.901 -> 1.053, p99 23.8->31.8,
  exposure 2.22->2.31) whose TTFT is unchanged (q 0.125/0.126) -> pure chaos in the huge-prompt tail.
  Real effect where intended: code_70 TTFT 3.619->3.568 (q 2.945->2.867), code_40 2.336->2.326, pd 4.342->4.335.
  mc ratio over runs 004..009: 0.942 0.981 1.001 0.901 0.915 1.053 -> +-7% noise on ONE scenario = +-0.8% on score.
  Decision: keep it (explainable, small real TTFT gain); judge further changes on means + mechanism, not mc p99.
- exp_010: score 0.993377 — + memory-shortage fallback (defer to late if every candidate lacks free decode KV memory).
  Identical to exp_009 (never triggers on dev: mem_wait = 0 everywhere) -> confirms determinism. Kept as a safety net
  for unseen memory-tight scenarios (early binding holds memory through prefill queueing).
- exp_011: score 0.995480 — + view path_bw bound: delivery >= start + kv / router.path_bw(view).
  mc mean 4.055->3.926 (ratio 0.948), conv 1.000, but code_40 2.434->2.464 (exposure 0.064->0.093),
  chunk 6.37->6.59, code_70 6.04->6.14. Interpretation: in mc (queue ~0) flows start at once, the view sees
  spine/bg state that the VQ cannot -> helps; in code_* (queue 1.7-3 s) the view at arrival is stale by the time the
  transfer starts -> reintroduces stale-view noise. Next: gate the view bound on (start - now) <= 0.25 s.
- exp_012: score 0.988138 — view bound gated on (start - now) <= 0.25 s. vs parent exp_010 (0.993377): better on both
  mean-only (0.9898->0.9871) and p99-only (0.9969->0.9892) decompositions. code_40 back to 2.431, mc 3.891 (0.945),
  chunk 1.015, synth 1.025 (p99 12.2, lottery). Keep (sensible mechanism, positive vs parent).
  Decomposition table (geo-mean of mean ratios / p99 ratios): exp_004 0.9867/0.9683 is still best on both;
  exp_007 (inflow VQ) 0.9889/0.9707. -> Next: switch the VQ back to exp_004's "all bytes at transfer start" model
  with the later additions kept, to see if the dump model is genuinely better for balancing. Reasoning: when the
  path is saturated (rho<1, the only case where the VQ matters) a streaming flow is backlogged and behaves like a
  bulk transfer from its start, so counting all bytes at start is the better model there.
- exp_013: score 0.977845 — VQ back to bulk-at-start (INFLOW_MODEL=False) + exact prefill est + mem fallback + gated view.
  (1) 0.988138 -> 0.977845 (-0.0103). ~= exp_004 (0.977479). (3) code_70 0.942, code_40 0.940, chunk 0.952 (best so far),
  mc 0.975 (lottery), synth 0.995, others ~1.0. Bulk model better on code_* in both pairs (004 vs 007, 013 vs 012).
- exp_014: score 1.002702 — WILD CARD: SRPT-style deprioritisation: late-bind prompts >= 4096 tokens when the VQ predicts
  exposure > 2x prefill span. (1) 0.977845 -> 1.002702 (worse). frac_early synth 0.23, mc 0.61.
  synth 0.995->1.186 (mean 3.78->4.59), mc mean 3.92->4.22; code_70 mean 6.08->5.99 but p99 17.8->18.8.
  (4) Losing the prefill overlap costs the deferred request ~its whole transfer; the bandwidth it frees for
  others does not pay that back. Abandoned: binding late as a *priority* mechanism does not work here.
- exp_015: score 0.995213 — DST_TIEBREAK 0.2 -> 1.0 (on exp_013 code). code_* slightly better (code_70 mean 5.96,
  code_40 0.937), but synth 0.995->1.110 (mean 3.78->4.02, +6%: beyond noise) and mc 1.019. Too strong.
- exp_016: score 0.992710 — DST_TIEBREAK 0.0. code_40 0.940->0.987 (exposure 0.052->0.091), synth 1.044, code_70 0.977.
  Grid {0, 0.2, 1.0} -> 0.9927 / 0.9778 / 0.9952: 0.2 kept. (Tie-break matters when the shared source uplink
  dominates every candidate's delivery estimate: without it the choice falls to decode cost / index order and
  destination balance is lost.)
- exp_017: score 0.977845 — exp_013 code restored (exact reproduction: deterministic).
- exp_018: score 0.977845 — same code, header comment updated. FINAL. (exp_004, 0.977479, is the simpler variant
  without the extras; the 0.0004 gap is far below the ~1% noise floor. Kept exp_018 for its robustness extras.)

## Totals
18 full runs: 3 reference (exp_001 threshold, exp_002 early copy, exp_003 late copy) + 15 policy runs.
Reference copies ref_early.py / ref_late.py are in engram/workspace/ (analysis only).
Analysis scripts used (pandas-free): per-request component breakdown and per-rack/spine byte balance
(the spine hash was re-computed OFFLINE for analysis only; the policy does not use it).

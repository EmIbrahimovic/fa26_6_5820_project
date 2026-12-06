# Agent 3 lab notebook

MY PLAN: I will try **externality-aware (marginal-cost) prefill dispatch** on top of agent 2's
reserve + agent 1's VQ early binding, because the per-request data show that even small prompts
pay ~0.5 s of *prefill time* (pf) in code_40/flowcap/pd although a lone <=512-token prompt takes
0.06 s: they ride in big batches. In whole-prompt mode a new prompt x appended to an instance's queue
joins that queue's last pending batch if it fits, which delays every prompt already in that batch by
~T(x) while x itself gains only the fixed cost (~20-45 ms) over starting its own batch. Greedy
least-finish ignores that externality. Cost = own finish + sum of delays imposed (greedy
minimisation of total latency). It is a scheduling-efficiency change, not a priority knob, so it
might move agent 2's mean/p99 frontier instead of sliding along it.
This is: [x] Continuing a promising approach from previous agent (prefill dispatch) with a new mechanism.

## Diagnosis before changes
- exp_001 = agent 2 final code re-run under the new 3-salt scoring: 0.955955 (matches digest 0.9560).
- RES_OFF mystery (digest harness note): quick_001 (variants/res0.py, RES_OFF=0, chunk + code_70 only):
  ttft_mean and prefill_queue_mean are IDENTICAL to RES_OFF=1 (chunk 3.369/2.923, code_70 3.162/2.479);
  only the network part differs (chunk exposed mean 2.208 vs 2.277, exposed p99 11.15 vs 12.45,
  second p99 18.41 vs 20.03). Prefill dynamics do not depend on the ECMP salt at all, and shifting
  the reserve by one index just rotates the prefill schedule, so the 3 salts average the hash
  only for a fixed (request -> instance) assignment; a rotation of the assignment draws new
  (src inst, dst inst, req id) hash inputs for every flow. => RES_OFF is still ECMP lottery
  (3 salts are not enough to average the p99 of ~15 huge transfers), not a prefill effect.
- Latency split (exp_001, salt 0): code_70 q 2.48 + pf 0.68 + exposed 2.29; synth exposed 2.77 of 3.82;
  code_40 q 1.43 + pf 0.61. Small prompts (<=512 tok, 26% of requests) in code_40: q 0.49, pf 0.48.
- Background is 4 rate-capped sub-flows per spine link; with >=3 KV flows per link it gets squeezed
  to the fair share, so KV throughput grows with KV concurrency (why deferring transfers loses).

## Runs
- exp_001: 0.955955 — agent 2 final code unchanged (baseline under 3-salt scoring).
- exp_002: 0.961601 — batch-join externality in dispatch (cost = own finish + m x extra batch time, m = prompts already
  in the pending batch the new prompt joins). (1) +0.0056 worse. (2) OK. (3) code_70 0.937 (mean 5.48->5.60, p99
  18.4->19.3), flowcap 0.975; code_40 mean 2.13->2.11. (4) pf drops (code_70 0.68->0.59) but q rises (2.48->2.63):
  avoiding joins makes more, smaller batches; prefill busy +2% (335.4->341.8 s, analysis/batches.py), which costs
  queueing at high load. Abandoned (EXT term removed).
- quick_001 (variants/res0.py): see diagnosis above (RES_OFF effect = network lottery, TTFT identical).
- exp_003: 0.960376 — capped priority margin: reserved backlog may lag the unreserved wait by at most 2 full-batch
  times (lim = now + max(0.5 wait, wait - 2 T(8192))). (1) +0.0044 worse. (3) pd: mean 3.86->4.09, p99 9.95->9.41
  (ratio unchanged: pure slide on the frontier); code_70 worse on BOTH (5.48->5.68, 18.4->18.9), chunk 0.919->0.930.
  (4) In the network-bound scenarios less small-prompt priority hurts mean and p99 (the tail there is big prompts'
  network exposure, and small prompts' KV no longer enters the network first). Reverted (PRIORITY_MARGIN=1e9).
- quick_004 (code_70, chunk, pd, synth): NETWORK SLACK = big prompts (u>=0.5) take the latest-finishing instance
  whose first-token time does not exceed the FIFO-VQ source-side delivery estimate (pipeline SRPT). code_70 0.901,
  chunk 0.908, pd 0.973, but synth 0.976->1.082 (big prompts q 0->0.45 s AND their exposure 3.76->3.99 s). In a
  processor-sharing network a later start is not absorbed by the backlog (delaying a flow delays its finish), and the
  FIFO VQ is badly calibrated for PS: predicted transfer 3.3-3.8 s for every size vs actual 0.85 s (<1k tok) and
  7.9 s (4-8k tok) in code_70 (analysis/vq_acc.py). Abandoned (NET_SLACK=False).
- variants quick_002 (slack 0.25) / quick_003 (SMALL_LOAD 1.0) on code_70/chunk/code_40: slack 0.25 code_70 0.935
  (mean 5.39 better, p99 19.95 worse: big prompts' q +0.14 and exposure +0.12), chunk 0.899, code_40 0.881;
  SMALL_LOAD 1.0 worse everywhere (0.957/0.937/0.892). Same frontier; p99 in code_70 moves +-5% with lottery.
- exp_005: 0.961927 — throughput-aware dispatch: cost = finish + (m + mu) x busy time added, mu = arrival rate x
  backlog / N (future arrivals the added busy time delays). (1) +0.006 worse. (3) code_40/pd/flowcap mean -1%,
  p99 +1-2%; code_70 0.929, mc 1.002. (4) Busy time went UP (code_40 338.0->340.7 s, batches 663->735): with the
  table profile T(n)/n is lowest near 2048 tokens (0.098 ms/tok) and ~0.114 at 4-8k, so joining a 2-4k batch costs
  more per token than a lone batch -- the "efficiency" the cost chases is a profile-interpolation artefact, and the
  real batch-efficiency headroom is small (queued batches already run at 0.1073 ms/tok, analysis/batch_eff.py).
  Abandoned (EFF_WEIGHT=0).
- exp_007: 0.953788 — RACK_TIEBREAK: exact first-token ties between prefill instances (idle instances; chunked
  equal step counts) are broken by the source rack's committed KV backlog (VQ of its uplinks) instead of index
  order. (1) -0.0022 (new best). (2) OK. (3) mc 0.977->0.952 (mean 4.04->3.93, exposure 2.28->2.18), synth 0.978
  (mean 3.87->3.85, p99 11.30->11.43), code_70 0.905->0.914 (mean identical, p99 18.37->18.75: ties in calm
  periods reshuffle the ECMP draw), chunk/code_40/pd/flowcap ~unchanged. (4) Where prefill is idle (mc, synth),
  the source rack is the network bottleneck and index-order tie-breaking ignores how many KV flows each rack
  already carries.
- exp_008: 0.951402 — RACK_TIEBREAK="joint": exact prefill ties spanning >1 rack are scored by the full binding
  cost each tied instance would get (VQ delivery + view bound + decode cost + dst term, i.e. _choose with that
  source), so prefill and decode are chosen jointly. (1) -0.0024 vs exp_007 (new best). (3) mc 0.936 (exposure
  2.13), synth 0.960 (mean 3.83, p99 11.06), chunk 0.898, but code_70 0.940 (mean 5.58, p99 19.5).
  (4) code_70: prefill q/pf identical to exp_007 (ties only permute instance labels); in-flight bytes at t=20-28
  higher. Offline spine analysis (analysis/spines.py, recomputes the hash for salt 0 -- analysis only) shows
  exp_008 drew a worse spine split on the decode-rack downlinks (rack2 101..149 GB, rack3 96..147 vs exp_007
  120..142): lottery, not the mechanism. Source-rack remaining-bytes imbalance (analysis/rackbal.py):
  synth 17% -> 13% (ru) / 15% (joint), mc 27% -> 27% / 22%.
- variants/exp_005 (variants/joint_res0.py = exp_008 code with RES_OFF=0): 0.960743 vs 0.9656 for agent 2 with
  RES_OFF=0 (digest) -> the same -0.5% as with RES_OFF=1 (0.9560 -> 0.9514), i.e. the gain survives a second
  lottery draw. mc 0.997 -> 0.947, chunk 0.964 -> 0.933, code_70 0.918 -> 0.931 (worse again), pd 0.965.
- quick (variants/tol01.py): joint tie-break over NEAR ties (finish within 0.1 x own span; cost = binding cost +
  finish difference): mc 0.958, synth 0.985, chunk 0.922, code_70 0.917 -> worse than exact ties on 3 of 4.
  Trading first-token time for network (agent 1's dead end) stays a dead end even when bounded. TIE_TOL=0.
- exp_009: 0.945840 — WILD CARD (cross-resource coupling): RESERVE_SLACK x 0.5 while the prefill racks' leaf
  uplinks look saturated in the view (used/capacity >= 0.95). (1) -0.0056. (3) code_70 0.940 -> 0.882 (mean 5.58
  -> 5.40, p99 19.5 -> 17.7), chunk 0.898 -> 0.909, pd 0.975 (view signal also fires on pd's background bursts).
  Salt-0 analysis: small prompts' q 1.06 -> 0.70 s, mid prompts' q +0.1..0.35 s, big prompts' q ~same but
  exposure 7.35 -> 6.73 s; part of the code_70 gain is a better spine draw (downlink max/mean 1.04/1.10 vs
  1.18/1.15). Second lottery draw (variants/exp_007 = variants/sat_res0.py, RES_OFF=0): 0.960743 -> 0.957302,
  code_70 0.931 -> 0.909, chunk 0.933 -> 0.917, pd 0.965 -> 0.974.
- exp_010: 0.945164 — same idea, signal from the router's OWN commitments: mean VQ backlog of the prefill racks'
  uplinks / VQ capacity >= one full prefill batch time T(8192) ~ 0.94 s ("the network drains slower than prefill
  produces"). Background bursts no longer trigger it: pd/code_40/flowcap bit-identical to exp_008. code_70 0.907
  (mean 5.355), chunk 0.877 (mean 5.487, p99 17.19).
- quick sweeps of SAT_SLACK on (code_70, chunk) [code_40 never triggers]: 1.0 (off) 0.940/0.898, 0.75 0.897/0.893,
  0.5 0.907/0.877, 0.25 0.876/0.869, 0.0 0.906/0.868. RES_OFF=0 draw: off 0.931/0.933, 0.5 0.888/0.907,
  0.25 0.892/0.902. Threshold SAT_BATCHES (with 0.25): 0.5 -> 0.890/0.892, 1.0 -> 0.876/0.869, 2.0 -> 0.924/0.893;
  pd and code_40 unaffected at all thresholds.
- exp_011: 0.940475 — SAT_SLACK 0.25 (effective slack 0.125 while backlogged). New best.
- exp_012: 0.940475 — FINAL: exp_011 with dead code removed (EXT/EFF dispatch, NET_SLACK, PRIORITY_MARGIN,
  near-tie window, view saturation signal, ru-only tie-break). Reproduces exp_011 exactly.

## Mean-only / p99-only geo-means vs min(early, late) (analysis/decomp.py)
  exp_001 (agent 2):   all9 mean 0.9237 p99 0.9894 | excl mc/synth mean 0.8975 p99 1.0058
  exp_008 (joint tie): all9 mean 0.9196 p99 0.9843 | excl mc/synth mean 0.8988 p99 1.0090
  exp_010 (SAT 0.5):   all9 mean 0.9135 p99 0.9779 | excl mc/synth mean 0.8912 p99 1.0005
  exp_012 (final):     all9 mean 0.9130 p99 0.9688 | excl mc/synth mean 0.8905 p99 0.9885
  => the SAT rule improves mean AND p99 on the non-lottery scenarios (it moves the frontier where the network is
  the bottleneck); the joint tie-break's gain is in mc/synth only.

## Totals
12 main experiment folders (exp_001-003, 005, 007-012 full; quick_004/006 partial) + variants/experiments
(quick_001-003, exp_005 joint RES_OFF=0, exp_007 SAT RES_OFF=0, further quick sweeps). 11 full-suite runs of
distinct code. Best: exp_011 = exp_012 = 0.940475.

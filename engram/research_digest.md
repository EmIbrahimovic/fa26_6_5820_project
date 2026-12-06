# Research Digest

Task: engram/task.md. One section per finished agent, appended by the harness. Scores: lower is better; 1.0 = better of early/late in every dev scenario.

## Agent 1 Summary

*Harness:* 18 full runs; best verified score 0.977479 in `Archive/agent_1/experiments/exp_004`

### Agent Mode
- Mode: EXPLORATION
- Reason: First agent; I found the main mechanism behind early binding's losses, fixed it, and mapped which other levers do and do not help.
### Best Result
- Score: 0.977845
- Experiment: exp_018 (same code as exp_013/exp_017; exp_004 = 0.977479 is the simpler variant without the extras, a noise-level difference)
- Code location: engram/workspace/new_algorithm.py
- Approach that achieved it: always-early binding + commitment-aware decode selection (fluid virtual queues per network resource), bulk-at-start queue model, view bandwidth bound only when the transfer starts within 0.25 s, exact replay of prefill FIFO batching, memory-shortage fallback to late
### What I Tried
1. Commitment-aware decode selection with fluid virtual queues (VQ), always early: score=0.977479 (exp_004) - working
   - What I did (the idea): For each resource (src NIC, dst NIC, src rack uplinks combined, dst rack downlinks combined, NVLink) the policy keeps a queue of committed KV bytes. The queue drains at an estimated KV capacity: NIC rate from cfg; core = rack uplink total x (1 - cfg background load). Commitments enter at estimated prefill start. Candidate cost = max over path resources of (start + (backlog + kv)/cap), minus (start + span), plus router.decode_cost, plus 0.2 x the destination-side term.
   - Reasoning behind it (why I tried it): Early-bound requests waiting in a prefill queue have no flows yet, so view.nflows/used cannot see them, and view.local_* is cleared at each 10 ms snapshot. Early binding therefore herds onto one destination rack. KV GB per decode rack: chunk2048 early 354/666 vs late 520/500; code_70 early 440/580 vs late 508/512.
   - Result: destination racks balanced (505/515). code_70 0.942, code_40 0.940, chunk 0.971, mc 0.942; the rest about 1.0.
   - Hyperparameters: DST_TIEBREAK=0.2
2. Network-aware prefill choice (pick the prefill instance by estimated KV arrival time; three variants): scores 0.986679 / 0.989761 / 0.984353 (exp_005/006/008) - abandoned
   - What I did (the idea): Chose the prefill instance by estimated KV arrival time, including source-rack backlog. Variants: full trade, ties only (within 1% of best first-token time), and retest with the rate-limited queue model.
   - Reasoning behind it (why I tried it): The source rack uplinks are the saturated resource in synth and mc.
   - Result: synth improved once (0.959) but mc and chunk got worse. Both source racks are saturated, so moving prompts between them gains nothing, and the queue model is not accurate enough to trade first-token time.
3. Rate-limited queue inflow (bytes enter at production rate over the prefill span): score=0.979731 (exp_007) - neutral to slightly worse; replaced
   - What I did (the idea): Fed each commitment into the queues at its production rate instead of all at once.
   - Reasoning behind it (why I tried it): mc has prompts of 70k–120k tokens whose KV trickles at about 1 GB/s.
   - Result: the bulk-at-start model is better on code_* in two paired comparisons (chunk 0.971/0.952 vs 0.980/1.015). When rho < 1, a streaming flow is backlogged and behaves like a bulk flow.
4. Exact replay of prefill FIFO batching: part of the best code - kept, small real gain
   - What I did (the idea): Replayed each instance's batching (≤8192 tokens per batch) instead of p.est_finish's one-giant-prompt estimate.
   - Reasoning behind it (why I tried it): For queues above 8192 tokens, the default estimate costs the whole queue as one prompt, using a quadratic extrapolation.
   - Result: first-token time code_70 3.619→3.568 s, code_40 2.336→2.326 s, pd 4.342→4.335 s. The score moved only through mc noise.
5. Router view bandwidth bound, delivery ≥ start + kv / router.path_bw(view): ungated 0.995480 (exp_011), gated 0.988138 (exp_012) - kept gated
   - What I did (the idea): Added the view-based bound, first always, then only when start - now ≤ 0.25 s.
   - Reasoning behind it (why I tried it): When there is no prefill queue, flows start at once and the view sees spine-level load and background that the queues cannot.
   - Result: ungated helped mc but hurt code_* (stale view). Gated beat its parent (exp_010) on both mean-only and p99-only score parts.
6. Memory-shortage fallback (late binding if every candidate lacks free KV memory): exp_010, identical to exp_009 - kept as a safety net
   - What I did (the idea): Returned None from on_arrival when the best candidate's decode_cost includes the memory penalty.
   - Reasoning behind it (why I tried it): Early binding holds decode memory through prefill queueing, which would hurt in memory-tight scenarios.
   - Result: never triggers on dev (memory wait is 0 everywhere); the identical score confirms the simulator is deterministic.
7. Wild card: SRPT-style deprioritisation (late-bind prompts ≥4096 tokens when predicted exposure > 2x span): score=1.002702 (exp_014) - abandoned
   - What I did (the idea): Deferred large prompts to late binding when the path was predicted to be heavily backlogged.
   - Reasoning behind it (why I tried it): Under max-min (processor-sharing) bandwidth, starting big flows later frees bandwidth for transfers whose users are already waiting.
   - Result: synth 1.186 (mean 3.78→4.59), mc mean worse. Losing the prefill overlap costs more than the freed bandwidth returns.
8. DST_TIEBREAK sweep {0, 0.2, 1.0}: 0.992710 / 0.977845 / 0.995213 (exp_016/013/015) - 0.2 kept
   - What I did (the idea): Varied the weight of the destination-side tie-break term.
   - Reasoning behind it (why I tried it): Check the sensitivity of the only tuned constant in the cost.
   - Result: 0 loses destination balance (code_40 exposure 0.052→0.091 s); 1.0 hurts synth (mean +6%).
### Key Insights
- Early binding's losses are not caused by the binding time. They come from forgetting commitments: early bindings waiting for prefill are invisible to the view, which causes destination-rack herding. Once the router remembers them, early beats late in every dev scenario (frac_early = 1.00 in the best run).
- In the network-bound scenarios (code_70, chunk2048, mc, synth) the source rack uplinks are saturated, e.g. synth ≈ 2 racks x 25 GB/s x (1 - 0.6) ≈ 20 GB/s. Any binding that keeps prefill overlap and balances destinations is near the floor. Background flows are rate-capped and get squeezed by max-min sharing, so real KV throughput exceeds cap x (1 - bg), e.g. 45–55 GB/s in code_70.
- conv, pd, flowcap and rackmixed have near-zero exposed transfer (flowcap's 0.17 s is set by the per-flow cap). Latency there is first-token time plus one decode iteration of about 0.04–0.05 s (decode table flat below batch 32), so ratios of about 1.0 are the floor for binding.
- The noise is large: mc's ratio swung 0.90–1.05 because its p99 depends on about 6 prompts of 70k–120k tokens whose exposed time (0.4–18 s) depends on which spine the hash picks. synth's p99 also moves ±5%. Compare variants on geo-mean mean-ratio and p99-ratio separately, and on direct parent/child pairs.
- Per-spine imbalance from the hash is real (mc spine bytes 177–330 GB), but the router is not meant to know the hash. I did not use topo.ecmp_spine in the policy, only offline in analysis.
### Recommended Next Steps
1. Improve the queue model's capacity estimate: estimate available core capacity online from view.used on core links (via router._est_links / _link_est) instead of cfg background load, and model background being squeezed by max-min. Check whether the code_* exposed time drops (now 2.2–2.5 s).
2. Use the view for decode-side state when the transfer starts soon: dec_batch/dec_ctx are already in decode_cost. Weighting the view bound smoothly by (start - now) instead of the 0.25 s hard gate may recover mc gains without hurting code_*.
3. Prefill dispatch is the only lever left for code_*/pd, where prefill queueing is 1.7–3.7 s of the latency. Try dispatch that accounts for batching synergy among small prompts (fixed cost about 45 ms per pass). Check first-token time on code_70/pd.
### Approaches That Didn't Work (and Why)
- Network-aware prefill placement (3 variants): both source racks are saturated simultaneously, so there is no source-side gain to buy, and the queue model is too coarse to justify trading first-token time.
- SRPT-style late binding of large prompts: the deferred request loses its whole prefill overlap, and the bandwidth it frees does not pay that back (synth 1.186).
- Ungated router-view bandwidth bound: for requests that wait in a long prefill queue, the view at arrival is stale by the time the transfer starts, which brings the herding noise back (code_40 exposure 0.064→0.093 s).
- Rate-limited queue inflow: less accurate than bulk-at-start in the saturated regime where the queue model matters.
- DST_TIEBREAK 0 or 1.0: 0 loses destination balance when the shared source uplink dominates every candidate; 1.0 overrides the decode-cost and exposure terms (synth mean +6%).

## Agent 2 Summary

*Harness:* 14 full runs; best verified score 0.961646 in `Archive/agent_2/experiments/exp_013`

### Agent Mode
- Mode: EXPLORATION
- Reason: I found a new lever, prefill dispatch to give small prompts priority, and mapped its mean/p99 trade-off along every knob I could think of.
### Best Result
- Score: 0.961646
- Experiment: exp_015 (identical code and result to exp_013)
- Code location: engram/workspace/new_algorithm.py
- Approach that achieved it: static reserve of small-prompt prefill instances with a work-conserving slack rule, on top of agent 1's commitment-aware early binding (VQ decode choice)
### What I Tried
1. Dynamic rank exclusion: score=1.001511 (exp_002) - abandoned
   - What I did (the idea): A prompt at work-quantile u could not use the floor(0.5·N·u) least-loaded prefill instances.
   - Reasoning behind it (why I tried it): Prefill queueing is 70–85% of latency in code_40, pd and flowcap, and about 50% in code_70 and chunk. Prompts ≤512 tokens are 26% of requests but only 2.5% of work.
   - Result: Almost no priority effect (code_40 q for ≤512-token prompts 1.48 → 1.38 s). The excluded set keeps changing identity, so all queues equalize back to global FIFO.
2. Static reserve of small-prompt instances (RESERVE_FRAC=1/8, no slack): score=0.995726 (exp_003) - promising, needed a fix
   - What I did (the idea): 2 of 16 instances (1 of 8 in pd) take only prompts in the bottom 6.25% of recent prefill work. Small prompts pick least finish time over all instances.
   - Reasoning behind it (why I tried it): The reserve must have a fixed identity, and the small prompts' work share must be below its capacity share, so its queue stays short.
   - Result: Small prompts' q 1.48 → 0.03 s. But p99 rose (pd 9.28 → 10.87, flowcap 5.39 → 6.33) because the reserved capacity sat idle while big prompts queued.
3. Work-conserving slack rule added to item 2: score=0.974125 (slack 0.25, exp_004) / 0.973285 (slack 0.5, exp_006) / 0.961646 (slack 0.5 with reserved set shifted by one index, exp_013 = final exp_015) - working
   - What I did (the idea): A big prompt may also use a reserved instance if it finishes there within slack x its wait on the best eligible instance.
   - Reasoning behind it (why I tried it): Give big prompts the reserved capacity back during bursts while keeping the reserved queues at most slack x the unreserved backlog.
   - Result (exp_013): code_40 0.907 (mean 2.42 → 2.14), pd 0.976 (4.38 → 3.86), flowcap 0.964, code_70 0.907 (6.08 → 5.50), chunk 0.908 (6.25 → 5.56). conv and rackmixed about 1.0.
   - Hyperparameters: RESERVE_FRAC=0.125, RESERVE_SLACK=0.5, SMALL_LOAD=0.5, SIZE_WINDOW=1000, RES_OFF=1. Agent 1's constants are unchanged.
4. Class-width sweep SMALL_LOAD {0.25, 0.5, 1.0}: 0.977603 / 0.973285 / 0.976236 (exp_008/006/007) - 0.5 kept
   - At 1.0 the small class itself fills the reserve during bursts. At 0.25 fewer requests benefit, and p99 is the same.
5. Two nested tiers (tier k takes u < k/16): score=0.965890 (exp_010) - equal within noise
   - Its raw score looks best only because mc happened to come out well (mc 0.924). On the 7 non-lottery scenarios it is 0.9573 vs 0.9524 for exp_006: more mean gain, more p99 cost.
6. Reserve of 1/16 of instances (1 of 16): score=0.978929 (exp_011) - worse; less mean gain, p99 not much better.
7. Spill rule on the reserved instance's start time instead of finish time: score=0.987137 (exp_009) - worse; idle reserved instances take big prompts and small prompts lose priority.
8. Tail protection (stop reserving when wait ≥ 0.8 x max wait seen so far): score=0.981638 (exp_012) - abandoned
   - p99 returned to baseline but the mean gain disappeared, because nearly every wait during a burst's growth is near the running max.
9. Wild card, pure SITA-E (4 size groups over all instances, with slack spill): score=1.002086 (exp_014) - abandoned; losing the shared pool kills p99 (pd 10.94, flowcap 6.43).
### Key Insights
- The ECMP lottery is large and also hits prefill placement. The spine hash includes the source instance, so moving prompts between instances reshuffles spines. Shifting the reserved set from {0,8} to {1,9} moved synth 1.084 → 0.983 and the total 0.9733 → 0.9616, with the other 7 scenarios unchanged. Judge changes on the geo-mean excluding synth and mc, and on mean-only and p99-only geo-means (script: Archive/agent_2/analysis_scripts/decomp2.py; rebuildable from refs.json and results/scenarios.csv).
- Priority through dispatch is the only prefill lever: queues are FIFO and committed at arrival. A reserved set works only with a fixed identity, a class work share below its capacity share, and some work conservation.
- There is a mean/p99 trade-off at about 1:1 at the margin. At a burst peak the unreserved backlog is about W/(N − k(1−slack)) instead of W/N, which is +6.7% for N=16, k=2, slack 0.5. That matches the observed p99 rise. Every knob I tried (slack, class width, tiers, k) slid along this frontier. Mean/p99 geo-means excluding the lottery scenarios: agent 1 0.978/0.974, exp_004 0.873/1.042, exp_006 0.902/1.006, exp_013 0.900/1.005, exp_010 0.884/1.037.
- Total prefill busy time did not change (pd 337.5 vs 337.9 s), so there is no batching-efficiency loss. The reserved instance was busy 84% vs 100% in pd's t=70–80 burst: it idles at the start and end of a burst, and nothing can be moved once the burst ends.
- conv, rackmixed and pd binding are at the floor. code_70 and chunk are network-bound (core at about 50 GB/s); the prefill priority also cut their exposure (2.47 → 2.29 s) because small KV caches enter the network first.
### Recommended Next Steps
1. Move the mean/p99 frontier rather than slide along it. The p99 cost is reserved capacity withheld at burst peaks, so try making the slack depend on something the router can see that predicts whether more small prompts will arrive soon, e.g. the small-prompt arrival rate over the last ~1 s. Withhold capacity only while small prompts keep coming. My max-wait tail rule (exp_012) was too blunt.
2. Do not try to separate exp_006, exp_010 and exp_013 by dev score; the differences are lottery. If you change placement, run at least two reserve offsets (RES_OFF) and compare the non-lottery geo-mean.
3. Untested robustness question: test scenarios with other P:D ratios or prompt distributions. The reserve now switches off below 8 prefill instances (floor(N/8)). A steady high-load, heavy-tailed scenario would show whether the p99 cost grows there.
4. For network-bound code_70 and chunk, agent 1's suggestion still stands (online core-capacity estimate in the VQ). Note that delaying big transfers loses bandwidth under processor-sharing, so prefill-side "network slack" ideas are risky.
### Approaches That Didn't Work (and Why)
- Dynamic exclusion of the k least-loaded instances: the reserved set has no fixed identity, so queues equalize back to global FIFO.
- Reserve without work conservation: idle reserved capacity during bursts, p99 +14–17%.
- Spill on the reserved instance's start time: idle reserved instances take big prompts, so small prompts lose priority.
- Tail protection based on max wait: bursts spend most of their growth near the running max, so the priority vanishes.
- Pure SITA-E: losing the shared pool hurts p99 badly, and size-variance reduction is not where the gain is.
- Larger (SMALL_LOAD 1.0) or smaller (0.25, or k=1 of 16) small class or reserve: worse than bottom 6.25% of work with k=N/8.

## Harness note (after Agent 2): scoring changed

Both agents found that which spine the ECMP hash picks for a few huge transfers swings single scenarios by +-10%. The simulator now has `network.ecmp_salt`, and run_simulation runs **every scenario under 3 salts (0, 1, 2) and averages the metrics** before scoring. Scores above this note are not comparable with scores below it. A full run now takes ~20-40 s.

Rescored under the new scoring (dev suite):
- early 1.0184, late 1.1446, threshold 1.0780
- Agent 1 exp_004 (simpler VQ): 0.9825; Agent 1 final code (exp_018): 0.9804
- Agent 2 final code (RES_OFF=1): 0.9560
- Agent 2 final code with RES_OFF=0: 0.9656 (code_70rps_chunk2048 0.964 vs 0.919, code_70rps_oversub8 0.918 vs 0.905, mc_oversub8_bg60 0.997 vs 0.977)

So the RES_OFF effect is NOT only the ECMP lottery: it survives averaging over three hash salts (the orchestrator also sees it on scenarios no agent sees). Which instances form the reserve matters systematically, most on chunked prefill, and nobody has explained why yet. Agent 2's reserve mechanism itself is a real gain over Agent 1 (0.98 -> 0.956-0.966).

## Agent 3 Summary

*Harness:* 10 full runs; best verified score 0.940475 in `Archive/agent_3/experiments/exp_011`

### Agent Mode
- Mode: EXPLORATION
- Reason: I tested five new mechanisms (prefill externality, capped priority margin, network-slack placement, throughput-aware dispatch, rack tie-breaking) and one wild card, and kept the two that held up on two hash draws.
### Best Result
- Score: 0.940475
- Experiment: exp_011 (exp_012 is the same code with dead code removed and gives the identical score)
- Code location: engram/workspace/new_algorithm.py
- Approach that achieved it: Agent 2's small-prompt reserve plus Agent 1's VQ early binding, with (a) a joint prefill/decode tie-break for exact prefill ties across racks and (b) a tighter reserve slack while the router's committed KV on the source uplinks takes longer to drain than one prefill batch
### What I Tried
1. Batch-join externality in dispatch: score=0.961601 - abandoned
   - What I did (the idea): Cost = own finish + (number of prompts in the pending batch the new prompt joins) x the extra batch time.
   - Reasoning behind it (why I tried it): Small prompts pay ~0.5 s of prefill time because they ride in big batches, which greedy least-finish ignores.
   - Result: Prefill time per request fell (code_70 0.68→0.59 s) but queueing rose (2.48→2.63 s) because there were more, smaller batches and prefill busy time went up 2%. code_70 0.937, flowcap 0.975.
2. Capped priority margin (reserved backlog lags the unreserved wait by at most 2 full-batch times): score=0.960376 - abandoned
   - What I did (the idea): Spill limit = max(0.5·wait, wait − 2·T(8192)).
   - Reasoning behind it (why I tried it): The p99 cost of the reserve is reserved capacity left idle at the end of large bursts.
   - Result: pd was a pure slide along the trade-off (mean +6%, p99 −5%, same ratio). code_70 and chunk got worse on both mean and p99: less small-prompt priority hurts where the network is the bottleneck.
3. Network slack (quick run only): big prompts take the latest-finishing instance that does not delay their FIFO-VQ network delivery - abandoned
   - What I did (the idea): Pipeline SRPT. Big prompts should not take early prefill slots if their KV will queue in the network anyway.
   - Reasoning behind it (why I tried it): The source uplinks are backlogged for about 20 s in code_70.
   - Result: code_70 0.901, chunk 0.908, but synth 1.082. In a processor-sharing network a later start is not absorbed: big prompts' exposure rose 3.76→3.99 s in synth. The FIFO VQ is badly calibrated for processor sharing: it predicts ~3.5 s for every size, versus actual 0.85 s for small prompts and 7.9 s for big ones.
4. Throughput-aware dispatch (cost = finish + (m + mu)·added busy time, mu = arrival rate × backlog / N): score=0.961927 - abandoned
   - What I did (the idea): Raise prefill throughput in bursts by favouring batch joins.
   - Reasoning behind it (why I tried it): Throughput is what bounds peak backlog, so a throughput gain would lower both mean and p99.
   - Result: Busy time went up, not down (code_40 338.0→340.7 s). In the table profile T(n)/n is lowest near 2048 tokens (0.098 ms/token) and ~0.114 at 4–8k, so the efficiency the cost chased is an interpolation artefact. Queued batches already run at 0.1073 ms/token, so the real headroom is small.
5. Rack tie-break for exact prefill ties: ru-backlog version 0.953788 (exp_007), joint version 0.951402 (exp_008) - working, kept (joint)
   - What I did (the idea): Exact first-token ties across racks are scored by the full binding cost (_choose with that source) instead of index order.
   - Reasoning behind it (why I tried it): Where prefill is idle (mc, synth) the source rack is the bottleneck, and source-rack remaining bytes were 17–27% imbalanced.
   - Result: mc 0.977→0.936, synth 0.976→0.960, chunk 0.919→0.898. code_70 0.905→0.940, which an offline spine analysis attributes to a worse spine draw. With RES_OFF=0 the score moved 0.9656→0.9607, the same −0.5%.
   - Hyperparameters: exact ties only. A near-tie window of 0.1 x own span was worse on 3 of 4 scenarios.
6. Wild card, network-bound reserve (SAT_SLACK): view-utilisation signal 0.945840 (exp_009), VQ-backlog signal 0.945164 (exp_010), SAT_SLACK 0.25 0.940475 (exp_011) - working, kept
   - What I did (the idea): While the mean VQ backlog of the prefill racks' uplinks divided by VQ capacity is at least T(max_batch) (~0.94 s), RESERVE_SLACK is multiplied by SAT_SLACK.
   - Reasoning behind it (why I tried it): When the network is the slower stage, big prompts' latency is set by the network drain, so withholding prefill from them costs little. Small prompts keep priority and their small KV enters the network first.
   - Result: code_70 0.876, chunk 0.869. Second hash draw (RES_OFF=0): code_70 0.931→0.892, chunk 0.933→0.902. code_40, pd and flowcap are bit-identical. The view-based signal also fired on pd's background bursts (noise), so I replaced it with the VQ signal.
   - Hyperparameters: SAT_SLACK sweep on code_70/chunk: 1.0 → 0.940/0.898, 0.75 → 0.897/0.893, 0.5 → 0.907/0.877, 0.25 → 0.876/0.869, 0 → 0.906/0.868. SAT_BATCHES: 0.5 → 0.890/0.892, 1.0 → 0.876/0.869, 2.0 → 0.924/0.893.
### Key Insights
- RES_OFF is lottery, not a prefill effect. With RES_OFF 0 vs 1, TTFT and prefill queueing are identical (chunk 3.369/2.923 s); only exposure differs (2.208 vs 2.277 s). Prefill dynamics don't depend on the salt, and shifting the reserve permutes which instance serves which request, which draws new hash inputs. 3 salts don't average the p99 of ~15 huge transfers: expect ±3–5% on code_70, chunk, mc and synth from any change that permutes placements.
- code_70/chunk are network-saturated for about 20 s: 60–130 concurrent KV flows per source rack, 36–47 GB/s of KV on 50 GB/s of uplinks. Under max-min sharing, big flows (7.4k tokens) see 10–15 s of exposure and make up the whole p99.
- Delaying a prompt's prefill is absorbed by the network only when it is deeply backlogged (code_70/chunk: big prompts' q +0.25 s, exposure −0.3..−0.6 s). It is not absorbed in moderately loaded synth (~15 flows per rack). Gate any such rule on the size of the backlog.
- Background is 4 rate-capped sub-flows per spine link and gets squeezed to the fair share once there are 3 or more KV flows on that link, so KV throughput grows with KV concurrency.
- Mean/p99 geo-means outside mc/synth: Agent 2 0.8975/1.0058, final 0.8905/0.9885. The SAT rule shifts the mean/p99 trade-off where the network is the bottleneck; in prefill-bound scenarios (pd, flowcap) the trade stays about 1:1.
- Reserved instances in mc are busy 14–16 s vs 47–110 s for the others, and mc_rackmixed TTFT is 1.713 vs 1.700 for early: the reserve wastes capacity with long prompts. It is small (0.8%) but is the reason rackmixed sits at 1.003.
### Recommended Next Steps
1. Build a processor-sharing network estimate to replace the FIFO VQ for timing decisions. Delay for a size-s flow ≈ (s + Σ_i min(r_i, s))/C, from per-flow commitments per source rack. It would give a calibrated, size-dependent version of the SAT rule (e.g., an adaptive slack or class width) and a better decode/rack choice. Check with analysis/vq_acc.py.
2. Fix the reserve for long-prompt workloads (mc/rackmixed). Let a big prompt use an idle reserved instance when the recent small-class arrival rate × its span is below about 1 expected small arrival. This should recover mc/rackmixed TTFT without touching the code trace.
3. Judge every placement change on two hash draws (RES_OFF 0 and 1, or another harmless permutation) and on the mean-only/p99-only geo-means (analysis/decomp.py). Single-run differences under ~2% on code_70, chunk, mc or synth are not evidence.
### Approaches That Didn't Work (and Why)
- Batch-join externality penalty: fewer joins means more batches and more busy time, so queueing grows at high load.
- Throughput-aware dispatch (rewarding low added busy time): the efficiency it chases is a profile-interpolation artefact (T(n)/n lowest at 2048 tokens), and busy time went up.
- Network-slack / latest-fit placement of big prompts: a processor-sharing network does not absorb later starts unless deeply backlogged (synth 1.082), and the FIFO VQ mispredicts by size.
- Capped priority margin and Agent 2's slack/class knobs in prefill-bound scenarios: they only slide along the 1:1 mean/p99 trade-off. Less priority hurts both metrics in network-bound scenarios.
- Near-tie (tolerance) joint tie-break: bounded trading of first-token time for network was worse on 3 of 4 scenarios, consistent with Agent 1's dead end.
- View-utilisation saturation signal: it fires on background bursts (pd) that the policy should not react to. The VQ backlog signal is cleaner.

## Harness note (after Agent 3): correction

The note after Agent 2 said the RES_OFF effect is "NOT only the ECMP lottery". Agent 3 showed TTFT and prefill queueing are identical under RES_OFF 0 and 1; only network exposure differs. Shifting the reserve changes which instance serves which request, and so the hash inputs, which 3 salts do not average out for the ~15 huge transfers that set p99. Treat the earlier claim as withdrawn: RES_OFF is lottery, and placement changes need two hash draws (e.g. RES_OFF 0 and 1) before they count as evidence. The orchestrator's unseen scenarios agree that each agent's mechanism helps under both offsets.

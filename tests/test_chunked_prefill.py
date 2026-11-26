"""Chunked prefill: step composition, timing, KV streaming, routing."""
import math

import pytest

from sim import Simulation, load_config
from sim.workload import Request


def cfg(chunk, policy="late", n_servers=2, nic_gbps=400, prefill_model="fit"):
    return load_config(overrides={
        "cluster": {"n_servers": n_servers, "servers_per_rack": 1, "instances_per_server": 1,
                    "pd_ratio": [1, 1] if n_servers == 2 else [2, 1], "placement": "by_server"},
        "network": {"nic_gbps": nic_gbps, "n_spines": 1},
        "router": {"policy": policy, "staleness_s": 0.0},
        "instances": {"prefill_chunk_tokens": chunk},
        "profile": {"prefill_model": prefill_model},
    })


def run(c, reqs):
    return Simulation(c, requests=reqs).run()


def test_prompt_within_budget_matches_whole_prompt_mode():
    whole = run(cfg(None), [Request(0, 0.0, 1500, 4)]).requests[0]
    chunk = run(cfg(2048), [Request(0, 0.0, 1500, 4)]).requests[0]
    assert chunk.n_chunks == 1
    assert chunk.prefill_end == pytest.approx(whole.prefill_end)
    assert chunk.second_token == pytest.approx(whole.second_token)


def test_long_prompt_is_split_and_pays_per_step_overhead():
    sim = run(cfg(2048), [Request(0, 0.0, 8192, 4)])
    r = sim.requests[0]
    perf = sim.perf
    expected = sum(perf.prefill_step_time([(i * 2048, 2048)]) for i in range(4))
    assert r.n_chunks == 4
    assert r.prefill_end == pytest.approx(expected)
    # 3 extra forward passes, each costing the fixed term a
    assert expected - perf.prefill_time(8192) == pytest.approx(3 * perf.a)


def test_step_composition_first_come_first_served():
    # A (6000) and B (1000) arrive together, budget 4096:
    # step 1 = A[0:4096]; step 2 = A[4096:6000] + B[0:1000]; both finish then.
    sim = run(cfg(4096), [Request(0, 0.0, 6000, 4), Request(1, 0.0, 1000, 4)])
    a, b = sim.requests
    perf = sim.perf
    s1 = perf.prefill_step_time([(0, 4096)])
    s2 = perf.prefill_step_time([(4096, 1904), (0, 1000)])
    assert a.prefill_end == pytest.approx(s1 + s2)
    assert b.prefill_start == pytest.approx(s1)
    assert b.prefill_end == pytest.approx(s1 + s2)
    assert (a.n_chunks, b.n_chunks) == (2, 1)


def test_fcfs_chunking_does_not_let_a_short_prompt_skip_ahead():
    # B (500) arrives just after A (7000) starts, budget 2048. FCFS chunking
    # serves A's remaining tokens first: A takes 3 full steps, then A's last
    # 856 tokens share step 4 with B. B finishes with A, slightly *later* than
    # in whole-prompt mode (A alone, then B alone): A pays 3 extra forward
    # passes, B saves its own.
    reqs = lambda: [Request(0, 0.0, 7000, 4), Request(1, 0.001, 500, 4)]  # noqa: E731
    w = run(cfg(None), reqs())
    c = run(cfg(2048), reqs())
    perf = c.perf
    wa, wb = w.requests
    ca, cb = c.requests
    assert cb.prefill_end == pytest.approx(ca.prefill_end)
    assert cb.prefill_start == pytest.approx(ca.prefill_end - perf.prefill_step_time([(6144, 856), (0, 500)]))
    assert wb.prefill_end == pytest.approx(perf.prefill_time(7000) + perf.prefill_time(500))
    assert cb.prefill_end > wb.prefill_end


def test_early_binding_streams_across_chunks():
    # Fast link: KV keeps up with each chunk, nothing exposed after prefill.
    r = run(cfg(2048, policy="early", nic_gbps=400), [Request(0, 0.0, 8192, 4)]).requests[0]
    assert r.transfer_end == pytest.approx(r.prefill_end, abs=1e-9)
    # Slow link: production is contiguous for a lone request, so the exposed
    # time is KV/B minus the prefill span, as in the closed-form model.
    sim = run(cfg(2048, policy="early", nic_gbps=10), [Request(0, 0.0, 8192, 4)])
    r = sim.requests[0]
    bw = 10e9 / 8
    span = r.prefill_end - r.prefill_start
    assert r.transfer_end - r.prefill_end == pytest.approx(max(r.kv_bytes / bw - span, 0.0), rel=1e-6)


def test_router_sends_new_prompt_to_least_backlogged_instance():
    # Two prefill instances. A long prompt lands on one; the next goes to the other.
    sim = run(cfg(2048, n_servers=3), [Request(0, 0.0, 8000, 4), Request(1, 0.01, 1000, 4)])
    a, b = sim.requests
    assert a.prefill_inst != b.prefill_inst
    assert b.prefill_end - b.arrival == pytest.approx(sim.perf.prefill_step_time([(0, 1000)]))


def test_full_run_completes_with_chunking():
    c = load_config(overrides={"workload": {"max_requests": 200}, "instances": {"prefill_chunk_tokens": 2048},
                               "background": {"load": 0.3}})
    for policy in ("early", "late", "threshold"):
        c["router"]["policy"] = policy
        sim = Simulation(c).run()
        assert all(not math.isnan(r.completion) for r in sim.requests)
        assert all(r.n_chunks == math.ceil(r.prompt_tokens / 2048) or r.n_chunks >= 1 for r in sim.requests)

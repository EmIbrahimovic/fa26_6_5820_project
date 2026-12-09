"""Deadline binding: start streaming at prefill end - margin * transfer time."""
import pytest

from sim import Simulation, load_config
from sim.metrics import exposed
from sim.workload import Request


def cfg(policy="deadline", flow_gbps=None, chunk=None, margin=1.5, n_servers=2):
    return load_config(overrides={
        "cluster": {"n_servers": n_servers, "servers_per_rack": 1, "instances_per_server": 1,
                    "pd_ratio": [1, 1], "placement": "by_server"},
        "network": {"n_spines": 1, "kv_flow_max_gbps": flow_gbps},
        "instances": {"prefill_chunk_tokens": chunk},
        "router": {"policy": policy, "staleness_s": 0.0, "deadline_margin": margin},
    })


def one(c, prompt=4096):
    return Simulation(c, requests=[Request(0, 0.0, prompt, 4)]).run().requests[0]


def test_fast_path_binds_late_in_prefill_and_hides_transfer():
    r = one(cfg())
    assert r.bind_mode == "deadline"
    assert r.prefill_start < r.bind_time < r.prefill_end
    # Binds 1.5 estimated transfer times before prefill ends ...
    assert r.prefill_end - r.bind_time == pytest.approx(1.5 * r.kv_bytes / r.est_bw, rel=1e-6)
    # ... so decode memory is held only that long before the first token,
    assert r.prefill_end - r.mem_reserved == pytest.approx(r.prefill_end - r.bind_time)
    assert r.prefill_end - r.mem_reserved < 0.2 * r.prefill_time
    # ... and the transfer still finishes with prefill.
    assert exposed(r) == pytest.approx(0.0, abs=1e-9)


def test_fast_path_matches_early_latency_and_beats_late():
    d, e, l = one(cfg()), one(cfg("early")), one(cfg("late"))
    assert d.second_token == pytest.approx(e.second_token, rel=1e-9)
    assert l.second_token > d.second_token + 0.9 * d.kv_bytes / d.est_bw


def test_slow_path_binds_at_prefill_start_like_jit():
    # 10 Gb/s per transfer: 4096 tokens of KV take ~1.07 s, prefill ~0.47 s.
    d, j = one(cfg(flow_gbps=10)), one(cfg("jit", flow_gbps=10))
    assert d.bind_time == pytest.approx(d.prefill_start)
    assert d.second_token == pytest.approx(j.second_token, rel=1e-9)
    assert d.decode_inst == j.decode_inst


def test_deadline_after_prefill_end_falls_back_to_late():
    # A deadline that lands after prefill (here a nonsensical negative
    # margin) must not double-bind: prefill end binds it late, the timer is a no-op.
    d, l = one(cfg(margin=-1.0)), one(cfg("late"))
    assert d.bind_mode == "late"
    assert d.second_token == pytest.approx(l.second_token, rel=1e-9)


def test_chunked_prefill_binds_during_prefill():
    r = one(cfg(chunk=2048), prompt=8192)
    assert r.n_chunks == 4
    assert r.bind_mode == "deadline"
    assert r.prefill_start < r.bind_time < r.prefill_end
    assert exposed(r) < 0.05


def test_many_requests_all_finish_and_router_state_drains():
    c = cfg(n_servers=4)
    reqs = [Request(i, 0.05 * i, 1000 + 400 * (i % 7), 8) for i in range(60)]
    sim = Simulation(c, requests=reqs).run()
    assert all(r.completion == r.completion for r in sim.requests)  # not NaN
    assert {r.bind_mode for r in sim.requests} <= {"deadline", "late"}
    assert sim.router.pending == {}
    assert all(r.mem_reserved >= r.bind_time for r in sim.requests)


# --- deadline_mem: bind at the deadline only into free decode memory ----------

def two_requests(policy):
    """One prefill and one decode instance with room for one request. The
    first request decodes 200 tokens, so it still holds the memory when the
    second request's deadline comes."""
    c = cfg(policy)
    c["instances"]["prefill_max_batch_tokens"] = 4096  # prompts run one after the other
    c["instances"]["decode_kv_capacity_gb"] = 1.7      # ~5,190 tokens: one request at a time
    reqs = [Request(0, 0.0, 4096, 200), Request(1, 0.0, 4096, 4)]
    return Simulation(c, requests=reqs).run().requests


def test_deadline_mem_matches_deadline_when_memory_is_free():
    a, b = one(cfg("deadline_mem")), one(cfg("deadline"))
    assert a.bind_mode == b.bind_mode == "deadline"
    assert a.bind_time == pytest.approx(b.bind_time)
    assert a.second_token == pytest.approx(b.second_token)


def test_deadline_mem_defers_to_prefill_end_when_memory_is_full():
    plain = two_requests("deadline")
    aware = two_requests("deadline_mem")
    # Plain deadline binds the second request before its prefill ends and
    # waits for memory; the memory-aware one leaves it unbound until then.
    assert plain[1].bind_mode == "deadline" and plain[1].bind_time < plain[1].prefill_end
    assert aware[1].bind_mode == "late"
    assert aware[1].bind_time == pytest.approx(aware[1].prefill_end)
    # Memory frees only when the first request completes, in both cases.
    assert aware[1].mem_reserved == pytest.approx(aware[0].completion)
    assert plain[1].mem_reserved == pytest.approx(plain[0].completion)
    assert aware[0].bind_mode == "deadline"

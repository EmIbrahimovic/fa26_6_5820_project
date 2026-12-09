"""Check the simulator against the closed-form model of plan §4, one request
at a time, no background traffic, no queueing:

  late : second token = T_pf + KV / B             + decode step
  early: second token = T_pf + max(0, KV / B - T_pf) + decode step

B is set by putting a single prefill and decode instance in different racks
and varying the NIC speed.
"""
import pytest

from analysis.math_model import late_beats_early, late_win_bw_ratio, late_win_rho, predict_second_token
from sim import Simulation, load_config, summarize
from sim.workload import Request


def one_request_cfg(policy, nic_gbps, prompt):
    return load_config(overrides={
        "cluster": {"n_servers": 2, "servers_per_rack": 1, "instances_per_server": 1,
                    "pd_ratio": [1, 1], "placement": "by_server"},
        "network": {"nic_gbps": nic_gbps, "oversubscription": 1.0, "n_spines": 1},
        "router": {"policy": policy, "staleness_s": 0.0},
        "workload": {"kind": "synthetic", "max_requests": 1, "prompt_tokens": prompt, "output_tokens": 4},
    })


@pytest.mark.parametrize("policy", ["early", "late"])
@pytest.mark.parametrize("nic_gbps", [5, 20, 40, 100, 400])
@pytest.mark.parametrize("prompt", [1024, 4096, 16000])
def test_single_request_matches_formula(policy, nic_gbps, prompt):
    cfg = one_request_cfg(policy, nic_gbps, prompt)
    req = Request(0, 0.0, prompt, 4)
    sim = Simulation(cfg, requests=[req]).run()
    r = sim.requests[0]
    assert r.path_kind == "cross"
    expected = predict_second_token(sim.perf, prompt, nic_gbps * 1e9 / 8, policy)
    assert r.second_token - r.arrival == pytest.approx(expected, rel=1e-6)


def test_early_hides_transfer_iff_rho_ge_1():
    prompt = 4096
    for nic, hidden in [(400, True), (5, False)]:
        cfg = one_request_cfg("early", nic, prompt)
        sim = Simulation(cfg, requests=[Request(0, 0.0, prompt, 4)]).run()
        r = sim.requests[0]
        exposed = r.transfer_end - r.prefill_end
        rho = (nic * 1e9 / 8) / (r.kv_bytes / r.prefill_time)
        assert (rho >= 1) == hidden
        assert (exposed < 1e-9) == hidden


def test_full_run_completes_all_requests():
    cfg = load_config(overrides={"workload": {"max_requests": 150}, "background": {"load": 0.3, "duty_cycle": 0.3}})
    for policy in ["early", "late", "threshold"]:
        cfg["router"]["policy"] = policy
        m = summarize(Simulation(cfg).run())
        assert m["n_completed"] == m["n_requests"] == 150
        assert m["bg_carried_load"] > 0


def test_late_win_threshold_values():
    assert late_win_rho(0.5) == pytest.approx(1.0)
    assert late_win_rho(0.25) == pytest.approx(1 / 3)
    assert late_win_bw_ratio(0.5) == pytest.approx(2.0)
    assert late_win_rho(1.0) == float("inf")
    assert late_win_rho(3.0) == float("inf")


@pytest.mark.parametrize("rho_e", [0.1, 0.25, 0.5, 0.8])
def test_late_win_threshold_matches_general_form(rho_e):
    t_pf, kv = 0.5, 1e9
    bw_e = rho_e * kv / t_pf
    edge = late_win_bw_ratio(rho_e) * bw_e
    assert late_beats_early(t_pf, kv, bw_e, edge * 1.01)
    assert not late_beats_early(t_pf, kv, bw_e, edge * 0.99)


@pytest.mark.parametrize("rho_e", [0.25, 0.5, 0.8])
def test_simulator_agrees_with_late_win_threshold(rho_e):
    """Run early on a path with rho_e and late on a path just above and just
    below the threshold bandwidth; the simulator must order them as predicted."""
    prompt = 4096
    probe = Simulation(one_request_cfg("early", 400, prompt), requests=[Request(0, 0.0, prompt, 4)])
    rate = probe.perf.kv_bytes(prompt) / probe.perf.prefill_time(prompt)  # bytes/s
    nic_e = rho_e * rate * 8 / 1e9
    nic_edge = late_win_bw_ratio(rho_e) * nic_e

    def second(policy, nic):
        sim = Simulation(one_request_cfg(policy, nic, prompt), requests=[Request(0, 0.0, prompt, 4)]).run()
        r = sim.requests[0]
        return r.second_token - r.arrival

    early = second("early", nic_e)
    assert second("late", nic_edge * 1.02) < early
    assert second("late", nic_edge * 0.98) > early


# --- decode memory-time --------------------------------------------------

@pytest.mark.parametrize("policy", ["early", "jit", "deadline", "late"])
@pytest.mark.parametrize("nic_gbps", [5, 400])
@pytest.mark.parametrize("prompt", [4096, 16000])
def test_simulator_matches_hold_time(policy, nic_gbps, prompt):
    """One request, no queueing: the decode reservation is held from binding
    to the last decode step exactly as hold_time() says, for every policy and
    on both a slow path (rho < 1) and a fast one."""
    from analysis.math_model import hold_time
    cfg = one_request_cfg(policy, nic_gbps, prompt)
    sim = Simulation(cfg, requests=[Request(0, 0.0, prompt, 4)]).run()
    r = sim.requests[0]
    step = sim.perf.decode_iter_time(1, prompt + 1)
    margin = cfg["router"]["deadline_margin"]
    expected = hold_time(sim.perf, prompt, 4, nic_gbps * 1e9 / 8, policy, step=step, margin=margin)
    assert r.completion - r.mem_reserved == pytest.approx(expected, rel=1e-4)


def test_memory_time_ordering_and_deadline_cases():
    from analysis.math_model import hold_time, memory_time
    from sim.config import ROOT
    from sim.profiles import PerfModel
    perf = PerfModel(load_config(), ROOT)
    fast, slow = 400e9 / 8, 5e9 / 8
    for bw in (fast, slow):
        e, j, d, l = (memory_time(perf, 32000, 64, bw, p) for p in ("early", "jit", "deadline", "late"))
        assert e >= j >= d
    # Fast path: deadline holds margin * x + decode, far below early.
    x = perf.kv_bytes(32000) / fast
    assert hold_time(perf, 32000, 64, fast, "deadline") == pytest.approx(1.5 * x + 63 * 0.040)
    assert memory_time(perf, 32000, 64, fast, "early") > 2 * memory_time(perf, 32000, 64, fast, "deadline")
    # Slow path (x > T_pf): deadline binds at prefill start, like jit.
    assert hold_time(perf, 4096, 64, slow, "deadline") == hold_time(perf, 4096, 64, slow, "jit")
    # Queueing only adds to early.
    assert hold_time(perf, 4096, 64, fast, "early", queue=2.0) == pytest.approx(
        hold_time(perf, 4096, 64, fast, "early") + 2.0)

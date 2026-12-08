"""The router's view must count streaming transfers it has committed to but
that have not started yet (early-bound prompts still queued for prefill)."""
from sim import Simulation, load_config
from sim.router import View
from sim.workload import Request


def queued_sim(count_pending: bool):
    cfg = load_config(overrides={
        "cluster": {"n_servers": 2, "servers_per_rack": 1, "instances_per_server": 1,
                    "pd_ratio": [1, 1], "placement": "by_server"},
        "network": {"oversubscription": 1.0, "n_spines": 1},
        "instances": {"prefill_max_batch_tokens": 4096},
        "router": {"policy": "early", "staleness_s": 0.0, "count_pending": count_pending},
    })
    # One prefill instance: the second prompt waits for the first.
    reqs = [Request(0, 0.0, 4096, 4), Request(1, 0.0, 4096, 4)]
    return Simulation(cfg, requests=reqs)


def test_queued_early_binding_is_counted_in_view():
    sim = queued_sim(True)
    sim.run(until=1e-6)  # both arrived; request 0 is prefilling, request 1 is queued
    r0, r1 = sim.requests
    assert r0.flow is not None and r1.flow is None
    assert list(sim.router.pending) == [r1.id]
    up = sim.topo.up[r1.prefill_inst]
    live = sum(f.rate for f in up.flows)
    view = View(sim)
    assert view.nflows[up.idx] == len(up.flows) + 1
    assert view.used[up.idx] > live


def test_pending_drained_after_run():
    sim = queued_sim(True)
    sim.run()
    assert sim.router.pending == {}
    assert all(r.second_token == r.second_token for r in sim.requests)  # not NaN


def test_count_pending_off_keeps_old_view():
    sim = queued_sim(False)
    sim.run(until=1e-6)
    assert sim.router.pending == {}

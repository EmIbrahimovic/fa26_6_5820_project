"""Wires everything together: workload -> router -> prefill -> network ->
decode -> metrics (plan §3, diagram in the paper).

Request lifecycle
  1. arrival: policy picks a prefill instance; it may also bind a decode
     instance now (early). The request joins the prefill queue.
  2. bind (early on arrival, jit at prefill start, deadline during prefill,
     late after prefill): the decode instance must grant KV memory before
     any bytes move.
  3. transfer starts once memory is granted *and* prefill has started.
     Early + prefill still running -> streaming flow (bytes appear as layers
     finish). Otherwise -> ordinary flow of the remaining KV.
  4. prefill end = first token. KV fully arrived -> request joins the decode
     batch; the first decode iteration it is part of yields the second token.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

from .background import BackgroundTraffic
from .config import ROOT
from .engine import Engine
from .instances import DecodeInstance, PrefillInstance
from .network import INF, Flow, Network, Production
from .policies import make_policy
from .profiles import PerfModel
from .router import Router
from .topology import Topology
from .workload import Request, load_requests


# Binding modes whose transfer streams KV during prefill.
STREAMING_MODES = ("early", "jit", "deadline")
PENDING = object()  # placeholder flow while a transfer's setup delay runs


def assign_roles(topo: Topology, pd_ratio, placement: str) -> list[str]:
    p, d = pd_ratio
    n = topo.n_instances
    n_prefill = max(1, min(n - 1, round(n * p / (p + d))))
    if placement == "by_server":
        order = list(range(n))
    elif placement == "instance_mixed":
        order = sorted(range(n), key=lambda i: (i % topo.ips, i // topo.ips))
    elif placement == "rack_mixed":
        def key(i):
            s = topo.server_of(i)
            return (s % topo.spr, s // topo.spr, i % topo.ips)
        order = sorted(range(n), key=key)
    else:
        raise ValueError(f"unknown placement {placement!r}")
    roles = ["decode"] * n
    for i in order[:n_prefill]:
        roles[i] = "prefill"
    return roles


class Simulation:
    def __init__(self, cfg: dict, root: Path = ROOT, requests: list[Request] | None = None):
        self.cfg = cfg
        self.rng = random.Random(cfg.get("seed", 0))
        self.engine = Engine()
        self.topo = Topology(cfg)
        self.net = Network(self.engine, self.topo.links)
        self.perf = PerfModel(cfg, root)

        inst_cfg = cfg["instances"]
        chunk = inst_cfg.get("prefill_chunk_tokens")
        if chunk:
            # Chunked steps are costed with the smooth fit (see PerfModel.prefill_step_time);
            # use it for whole-prompt estimates too so the two stay consistent.
            self.perf.use_fit = True
        cap_tokens = int(float(inst_cfg["decode_kv_capacity_gb"]) * 1e9 / self.perf.kv_bytes_per_token)
        self.roles = assign_roles(self.topo, cfg["cluster"]["pd_ratio"], cfg["cluster"]["placement"])
        self.prefill: list[PrefillInstance] = []
        self.decode: list[DecodeInstance] = []
        for i, role in enumerate(self.roles):
            if role == "prefill":
                self.prefill.append(PrefillInstance(len(self.prefill), i, self,
                                                    int(inst_cfg["prefill_max_batch_tokens"]), chunk))
            else:
                self.decode.append(DecodeInstance(len(self.decode), i, self, cap_tokens,
                                                  int(inst_cfg["decode_max_batch"])))
        self.decode_by_inst = {d.inst: d for d in self.decode}
        self.prefill_by_inst = {p.inst: p for p in self.prefill}

        net = cfg["network"]
        cap = net.get("kv_flow_max_gbps")
        self.kv_flow_cap = float(cap) * 1e9 / 8 if cap else INF
        # Streaming goodput: per-layer writes cost something, so a streaming
        # transfer gets at most this fraction of its instance link.
        self.stream_eff = float(net.get("stream_efficiency", 1.0))
        # Setup/handshake before a transfer that starts after prefill ended
        # (late binding's pull). Streaming transfers set up while the prompt
        # waits in the prefill queue, so theirs is hidden.
        self.post_prefill_setup = float(net.get("post_prefill_setup_s", 0.0))
        self.kv_core_bytes = 0.0

        self.router = Router(self, cfg)
        self.policy = make_policy(cfg["router"]["policy"], self, cfg)
        self.background = BackgroundTraffic(self, cfg, random.Random(self.rng.random()))
        self.requests = requests if requests is not None else load_requests(cfg, root, cap_tokens)
        self._next_arrival = 0

    # --- driver ------------------------------------------------------------
    def run(self, until: float | None = None) -> "Simulation":
        self.router.start()
        self.background.start()
        if self.requests:
            self.engine.at(self.requests[0].arrival, self._arrive)
        self.engine.run(until)
        return self

    def _arrive(self) -> None:
        req = self.requests[self._next_arrival]
        self._next_arrival += 1
        if self._next_arrival < len(self.requests):
            self.engine.at(self.requests[self._next_arrival].arrival, self._arrive)
        req.kv_bytes = self.perf.kv_bytes(req.prompt_tokens)
        req.production = Production(req.kv_bytes)
        p = self.policy.choose_prefill(req)
        req.prefill_inst = p.inst
        view = self.router.view()
        dec = self.policy.on_arrival(req, view)
        if dec is not None:
            self._bind(req, dec, "early", view)
        p.enqueue(req)

    # --- callbacks from instances -----------------------------------------
    def on_prefill_start(self, req: Request) -> None:
        if req.decode_inst < 0:
            view = self.router.view()
            dec = self.policy.on_prefill_start(req, view)
            if dec is not None:
                # Starts the transfer once memory is granted.
                self._bind(req, dec, self.policy.stream_mode, view)
                return
        if req.reserved and req.flow is None:
            self._start_transfer(req)

    def deferred_bind(self, req: Request) -> None:
        """A policy's timer fired during prefill (deadline binding). Prefill
        may already have finished and bound the request late; then do nothing."""
        if req.decode_inst >= 0:
            return
        view = self.router.view()
        dec, span = self.policy.on_deadline(req, view)
        if dec is not None:  # None: the policy defers to prefill end (late)
            self._bind(req, dec, self.policy.stream_mode, view, span)

    def on_production(self, req: Request) -> None:
        """A prefill step produced another piece of this request's KV."""
        if req.flow is not None:
            self.net.production_changed(req.flow)

    def on_prefill_done(self, req: Request) -> None:
        if req.decode_inst < 0:
            view = self.router.view()
            dec = self.policy.on_prefill_done(req, view)
            self._bind(req, dec, "late", view)

    def on_memory_reserved(self, req: Request) -> None:
        req.reserved = True
        req.mem_reserved = self.engine.now
        if not math.isnan(req.prefill_start) and req.flow is None:
            self._start_transfer(req)

    # --- binding and transfer ---------------------------------------------
    def _bind(self, req: Request, dec: DecodeInstance, mode: str, view, span: float | None = None) -> None:
        """``span``: prefill time left for a streaming transfer to overlap
        (default: the whole prefill, ``req.est_span``)."""
        req.decode_inst = dec.inst
        req.bind_mode = mode
        req.bind_time = self.engine.now
        req.path_kind = self.topo.path_kind(req.prefill_inst, dec.inst)
        if mode in STREAMING_MODES:
            # Expected rate: the KV must be sent within the overlap left.
            rate = req.kv_bytes / max(span if span is not None else req.est_span, 1e-9)
        else:
            rate = req.est_bw
        self.router.note_bind(view, req, dec, min(rate, req.est_bw))
        if mode in STREAMING_MODES:
            self.router.add_pending(req, min(rate, req.est_bw))
        if dec.request_memory(req):
            self.on_memory_reserved(req)

    def _start_transfer(self, req: Request) -> None:
        now = self.engine.now
        # Early (or prefill-start) binding streams KV while prefill still
        # produces it; otherwise (late binding, or memory granted only after
        # prefill) send it in one go.
        streaming = req.bind_mode in STREAMING_MODES and not req.production.complete_by(now)
        if not streaming and self.post_prefill_setup > 0 and not req.setup_done:
            req.setup_done = True
            req.flow = PENDING  # keeps other callbacks from starting it twice
            self.engine.after(self.post_prefill_setup, self._start_after_setup, req)
            return
        links = self.topo.path(req.prefill_inst, req.decode_inst, key=req.id)
        cap = self.kv_flow_cap
        if streaming and self.stream_eff < 1.0:
            cap = min(cap, self.stream_eff * self.topo.up[req.prefill_inst].capacity)
        flow = Flow(
            links, req.kv_bytes, kind="kv", cap=cap, on_done=self._transfer_done, meta=req,
            prod=req.production if streaming else None,
        )
        req.flow = flow
        req.transfer_start = now
        self.router.drop_pending(req)
        if req.path_kind == "cross":
            self.kv_core_bytes += req.kv_bytes
        self.net.add_flow(flow)

    def _start_after_setup(self, req: Request) -> None:
        req.flow = None
        self._start_transfer(req)

    def _transfer_done(self, flow: Flow) -> None:
        req: Request = flow.meta
        req.transfer_end = self.engine.now
        req.flow = None
        self.decode_by_inst[req.decode_inst].kv_arrived(req)

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ..instances import DecodeInstance, PrefillInstance
    from ..router import View
    from ..system import Simulation
    from ..workload import Request


class Policy:
    name = "base"
    # bind_mode recorded for bindings made once prefill has started.
    stream_mode = "jit"

    def __init__(self, sim: "Simulation", cfg: dict):
        self.sim = sim
        self.router = sim.router
        self.cfg = cfg

    def choose_prefill(self, req: "Request") -> "PrefillInstance":
        """Send the prompt where it would get its first token soonest.

        The router dispatches every prefill itself, so it knows prefill
        backlogs exactly; staleness applies only to network and decode state.
        Whole-prompt mode: time until the instance is free + this prompt's
        prefill. Chunked mode: steps needed to clear the instance's unfinished
        tokens plus this prompt (first-come-first-served chunking means a new
        prompt finishes only after everything ahead of it)."""
        now = self.sim.engine.now
        n = len(self.sim.prefill)
        return min(self.sim.prefill,
                   key=lambda p: (p.est_finish(now, req.prompt_tokens), (p.idx - req.id) % n))

    def prefill_span(self, req: "Request") -> float:
        """Expected time from this request's first prefill chunk to its last:
        how long its KV takes to appear, i.e. the overlap early binding gets.
        Whole-prompt mode: its prefill time. Chunked mode: longer when the
        instance is busy, since its chunks share steps with other prompts."""
        p = self.sim.prefill_by_inst[req.prefill_inst]
        return p.est_span(self.sim.engine.now, req.prompt_tokens)

    def on_arrival(self, req: "Request", view: "View") -> Optional["DecodeInstance"]:
        return None

    def on_prefill_start(self, req: "Request", view: "View") -> Optional["DecodeInstance"]:
        """Called when an unbound request's prefill starts (its first chunk in
        chunked mode). Return a decode instance to bind now, or None."""
        return None

    def on_prefill_done(self, req: "Request", view: "View") -> "DecodeInstance":
        dec, bw = self.router.best_decode(view, req, overlap=0.0)
        self._record(req, bw, req.prefill_time)
        return dec

    def _record(self, req: "Request", bw: float, prefill_time: float) -> None:
        kv = self.sim.perf.kv_bytes(req.prompt_tokens)
        req.est_bw = bw
        req.rho_est = bw / (kv / prefill_time) if prefill_time > 0 else float("inf")

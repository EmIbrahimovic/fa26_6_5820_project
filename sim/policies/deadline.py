"""Deadline binding: bind (and start streaming) as late as possible while
still hiding the whole transfer behind prefill.

Early binding hides the transfer but reserves decode KV memory for the whole
prefill (and, on arrival, the prefill queue too); late binding holds no
memory before the first token but exposes the whole transfer. A stream only
has to *start* by

    prefill_end - kv_bytes / path_bandwidth

to finish when prefill does: KV produced before that is backlog the stream
sends at full path speed. This policy binds then, scaled by a safety margin,
and picks the decode instance from the view at that moment.

* Slow path (kv/bw >= remaining prefill / margin): binds at prefill start,
  exactly like ``jit``.
* Fast path: binds near the end of prefill, so decode memory is held for
  about ``margin * kv/bw`` before the first token (as late binding would) while
  the transfer still hides behind prefill (as early binding's would).

The deadline is set when prefill starts, from the bandwidth of the instance
late binding would pick at that moment (overlap 0). ``router.deadline_margin``
(default 1.5) multiplies the estimated transfer time to absorb estimation
error: the path can get slower between the estimate and the transfer.
"""
from __future__ import annotations

import math

from .base import Policy


class DeadlineBinding(Policy):
    name = "deadline"
    stream_mode = "deadline"

    def __init__(self, sim, cfg):
        super().__init__(sim, cfg)
        self.margin = float(cfg["router"].get("deadline_margin", 1.5))

    def remaining_span(self, req) -> float:
        """Expected time until this request's last KV piece is produced."""
        now = self.sim.engine.now
        p = self.sim.prefill_by_inst[req.prefill_inst]
        if p.chunk is None:
            return max(req.prefill_end - now, 0.0)  # whole-prompt batch: known exactly
        # Chunked: the running step, then one full step per remaining chunk
        # (FCFS serves a started prompt every step until it finishes).
        run = max(p.busy_until - now, 0.0) if p.busy else 0.0
        left = req.prompt_tokens - req.prefilled
        return run + math.ceil(left / p.chunk) * p._full_step()

    def on_prefill_start(self, req, view):
        span = req.est_span = self.remaining_span(req)
        kv = self.sim.perf.kv_bytes(req.prompt_tokens)
        _, bw = self.router.best_decode(view, req, overlap=0.0)
        wait = span - self.margin * kv / bw
        if wait <= 0.0:
            dec, _ = self.on_deadline(req, view)
            return dec
        self.sim.engine.after(wait, self.sim.deferred_bind, req)
        return None

    def on_deadline(self, req, view):
        """Pick the decode instance now. Returns (instance, remaining
        prefill); instance None = do not bind yet (prefill end will bind late)."""
        span = self.remaining_span(req)
        dec, bw = self.router.best_decode(view, req, overlap=span)
        self._record(req, bw, req.est_span)
        return dec, span


class MemoryAwareDeadline(DeadlineBinding):
    """Deadline binding that binds only into free decode memory.

    At the deadline (or at prefill start, on a slow path) it binds only if the
    chosen decode instance can grant the request's KV memory now. Otherwise it
    leaves the request unbound and binds it late, at prefill end, with a
    fresh view: queueing for memory that is not there would only hold the
    request in one instance's queue, and on a slow path would reserve memory
    for the whole prefill once it is granted.
    """

    name = "deadline_mem"

    def on_deadline(self, req, view):
        dec, span = super().on_deadline(req, view)
        if self.router.mem_free(view, dec) < req.mem_tokens:
            return None, span
        return dec, span

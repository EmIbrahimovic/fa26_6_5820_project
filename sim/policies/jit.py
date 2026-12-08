"""Prefill-start binding ("jit"): pick the decode instance when the request's
prefill starts, not when it arrives.

Streaming only needs a destination before the first layer's KV exists, so
binding at prefill start keeps early binding's full overlap. What it drops is
the time the prompt spent waiting in the prefill queue: under load that wait
is the bulk of how stale an arrival-time decision is by the time bytes move,
and decode memory is no longer held while the prompt queues.
"""
from __future__ import annotations

import math

from .base import Policy


class PrefillStartBinding(Policy):
    name = "jit"

    def on_prefill_start(self, req, view):
        p = self.sim.prefill_by_inst[req.prefill_inst]
        now = self.sim.engine.now
        if p.chunk is None:
            span = req.prefill_end - now  # whole-prompt batch: known exactly
        else:
            # First chunk is running; FCFS serves it every step until done.
            left = req.prompt_tokens - req.prefilled
            span = (1 + math.ceil(left / p.chunk)) * p._full_step()
        req.est_span = span
        dec, bw = self.router.best_decode(view, req, overlap=span)
        self._record(req, bw, span)
        return dec

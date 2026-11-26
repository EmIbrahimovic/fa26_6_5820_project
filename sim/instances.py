"""Prefill and decode instances (plan §3.6, §3.8).

PrefillInstance
  FIFO queue. When idle it takes queued prompts up to ``max_batch_tokens``
  (always at least one) and runs them as one batch whose duration comes from
  the profile. All prompts in the batch finish together; their KV caches are
  produced uniformly over the batch (layer by layer).

  The prefill side's KV memory is not modelled (assumed large enough to hold
  KV until it has been sent).

DecodeInstance
  KV memory measured in tokens. A request must *reserve* memory for
  ``prompt + output`` tokens before its KV may be sent (KV needs somewhere to
  land); reservations are granted FIFO. Once the KV has fully arrived the
  request joins the running batch at the next iteration boundary (continuous
  batching). Each iteration produces one token for every request in the batch.
"""
from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .system import Simulation
    from .workload import Request


class PrefillInstance:
    """Two modes, chosen by ``instances.prefill_chunk_tokens``:

    Whole-prompt (null, default): when idle, take queued prompts in arrival
    order up to ``max_batch_tokens`` (at least one; stop at the first that
    does not fit) and run them as one forward pass. All finish together; each
    request's KV is produced uniformly over the batch.

    Chunked (an integer C): every step is one forward pass over at most C
    tokens, filled first-come-first-served: requests already part-way through
    prefill continue first, then new requests are pulled from the queue. A
    prompt longer than the remaining budget is cut, and its next chunk runs in
    the next step. A request's KV is produced chunk by chunk: its production
    schedule has one piece per step it took part in. Under first-come-first-
    served filling those steps are consecutive (a prompt starts only once
    everything ahead of it fits in the budget, and from then on it is served
    every step), but the rate changes from step to step because its share of
    each step differs. Its first token comes at the end of the step holding
    its last chunk. As in vLLM, chunks of one request never move to another
    instance (its earlier KV lives there).
    """

    def __init__(self, idx: int, inst: int, sim: "Simulation", max_batch_tokens: int,
                 chunk_tokens: int | None = None):
        self.idx = idx
        self.inst = inst
        self.sim = sim
        self.max_batch_tokens = max_batch_tokens
        self.chunk = int(chunk_tokens) if chunk_tokens else None
        self.queue: deque["Request"] = deque()  # not started
        self.queued_tokens = 0
        self.active: list["Request"] = []        # chunked: started, not finished (FIFO)
        self.busy = False
        self.busy_until = 0.0
        self.busy_time = 0.0
        self.steps = 0

    # --- load estimates used by the router ----------------------------------
    def backlog_tokens(self) -> int:
        """Prompt tokens not yet scheduled into a step (excludes the step running now)."""
        return self.queued_tokens + sum(r.prompt_tokens - r.prefilled for r in self.active)

    def est_wait(self, now: float) -> float:
        """Whole-prompt mode: rough time until a newly queued prompt would start."""
        run = max(self.busy_until - now, 0.0) if self.busy else 0.0
        return run + (self.sim.perf.prefill_time(self.queued_tokens) if self.queued_tokens else 0.0)

    def _full_step(self) -> float:
        return self.sim.perf.prefill_step_time([(0, self.chunk)])

    def est_finish(self, now: float, n: int) -> float:
        """Estimated time until a new n-token prompt sent here gets its first token."""
        if self.chunk is None:
            return self.est_wait(now) + self.sim.perf.prefill_time(n)
        run = max(self.busy_until - now, 0.0) if self.busy else 0.0
        steps = math.ceil((self.backlog_tokens() + n) / self.chunk)
        return run + steps * self._full_step()

    def est_span(self, now: float, n: int) -> float:
        """Estimated time from this prompt's first chunk to its first token:
        how long its KV takes to appear (the overlap early binding can use)."""
        if self.chunk is None:
            return self.sim.perf.prefill_time(n)
        backlog = self.backlog_tokens()
        first = backlog // self.chunk                  # full steps before its first chunk
        last = math.ceil((backlog + n) / self.chunk)  # step holding its last chunk
        return (last - first) * self._full_step()

    # --- execution ------------------------------------------------------------
    def enqueue(self, req: "Request") -> None:
        self.queue.append(req)
        self.queued_tokens += req.prompt_tokens
        if not self.busy:
            if self.chunk is None:
                self._start()
            else:
                self._start_chunked()

    def _start(self) -> None:
        batch = [self.queue.popleft()]
        tokens = batch[0].prompt_tokens
        while self.queue and tokens + self.queue[0].prompt_tokens <= self.max_batch_tokens:
            r = self.queue.popleft()
            batch.append(r)
            tokens += r.prompt_tokens
        self.queued_tokens -= tokens
        sim = self.sim
        now = sim.engine.now
        t = sim.perf.prefill_time_batch([r.prompt_tokens for r in batch])
        self.busy = True
        self.busy_until = now + t
        self.busy_time += t
        self.steps += 1
        for r in batch:
            r.prefill_start = now
            r.prefill_end = now + t
            r.prefill_time = t
            r.prefilled = r.prompt_tokens
            r.n_chunks = 1
            r.production.add(now, now + t, 0.0, r.kv_bytes, final=True)
        for r in batch:
            sim.on_prefill_start(r)
        sim.engine.at(now + t, self._finish, batch)

    def _finish(self, batch: list["Request"]) -> None:
        self.busy = False
        for r in batch:
            self.sim.on_prefill_done(r)
        if self.queue and not self.busy:
            self._start()

    def _start_chunked(self) -> None:
        budget = self.chunk
        chunks: list[tuple["Request", int, int]] = []
        for r in self.active:
            if budget == 0:
                break
            ln = min(r.prompt_tokens - r.prefilled, budget)
            if ln > 0:
                chunks.append((r, r.prefilled, ln))
                budget -= ln
        while budget > 0 and self.queue:
            r = self.queue.popleft()
            self.queued_tokens -= r.prompt_tokens
            self.active.append(r)
            ln = min(r.prompt_tokens, budget)
            chunks.append((r, 0, ln))
            budget -= ln
        if not chunks:
            self.busy = False
            return
        sim = self.sim
        now = sim.engine.now
        t = sim.perf.prefill_step_time([(o, ln) for _, o, ln in chunks])
        self.busy = True
        self.busy_until = now + t
        self.busy_time += t
        self.steps += 1
        kv_per_tok = sim.perf.kv_bytes_per_token
        finished = []
        for r, o, ln in chunks:
            if o == 0:
                r.prefill_start = now
            r.prefilled = o + ln
            r.n_chunks += 1
            last = r.prefilled >= r.prompt_tokens
            r.production.add(now, now + t, o * kv_per_tok, (o + ln) * kv_per_tok, final=last)
            if last:
                r.prefill_end = now + t
                finished.append(r)
        for r, o, ln in chunks:
            if o == 0:
                sim.on_prefill_start(r)   # may start an early-bound streaming transfer
            else:
                sim.on_production(r)      # a running transfer sees the new piece
        sim.engine.at(now + t, self._finish_chunked, finished)

    def _finish_chunked(self, finished: list["Request"]) -> None:
        self.busy = False
        for r in finished:
            self.active.remove(r)
            r.prefill_time = r.prefill_end - r.prefill_start
            self.sim.on_prefill_done(r)
        if (self.active or self.queue) and not self.busy:
            self._start_chunked()


class DecodeInstance:
    def __init__(self, idx: int, inst: int, sim: "Simulation", capacity_tokens: int, max_batch: int):
        self.idx = idx
        self.inst = inst
        self.sim = sim
        self.capacity = capacity_tokens
        self.max_batch = max_batch
        self.reserved = 0           # tokens reserved (bound + transferring + running)
        self.waiting: deque["Request"] = deque()  # bound, waiting for memory
        self.waiting_tokens = 0
        self.inbound = 0            # reserved but KV not yet fully arrived
        self.ready: deque["Request"] = deque()    # KV arrived, waiting for next iteration
        self.batch: list["Request"] = []
        self.batch_ctx = 0          # sum of context lengths in the running batch
        self.running = False
        self.busy_time = 0.0

    @property
    def free_tokens(self) -> int:
        return self.capacity - self.reserved - self.waiting_tokens

    def request_memory(self, req: "Request") -> bool:
        """Reserve KV memory now if possible, else queue (FIFO)."""
        need = req.mem_tokens
        if not self.waiting and self.reserved + need <= self.capacity:
            self.reserved += need
            self.inbound += 1
            return True
        self.waiting.append(req)
        self.waiting_tokens += need
        return False

    def _release(self, req: "Request") -> None:
        self.reserved -= req.mem_tokens
        while self.waiting and self.reserved + self.waiting[0].mem_tokens <= self.capacity:
            r = self.waiting.popleft()
            self.waiting_tokens -= r.mem_tokens
            self.reserved += r.mem_tokens
            self.inbound += 1
            self.sim.on_memory_reserved(r)

    def kv_arrived(self, req: "Request") -> None:
        self.inbound -= 1
        self.ready.append(req)
        if not self.running:
            self._iterate()

    def _iterate(self) -> None:
        while self.ready and len(self.batch) < self.max_batch:
            r = self.ready.popleft()
            self.batch.append(r)
            self.batch_ctx += r.prompt_tokens + 1
        if not self.batch:
            self.running = False
            return
        self.running = True
        t = self.sim.perf.decode_iter_time(len(self.batch), self.batch_ctx)
        self.busy_time += t
        self.sim.engine.after(t, self._iter_done)

    def _iter_done(self) -> None:
        now = self.sim.engine.now
        keep = []
        finished = []
        for r in self.batch:
            r.decoded += 1
            self.batch_ctx += 1
            if r.decoded == 1:
                r.second_token = now
            if 1 + r.decoded >= r.output_tokens:
                finished.append(r)
            else:
                keep.append(r)
        self.batch = keep
        for r in finished:
            r.completion = now
            self.batch_ctx -= r.prompt_tokens + 1 + r.decoded
            self._release(r)
        self._iterate()

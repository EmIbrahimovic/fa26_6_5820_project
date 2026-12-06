"""Flow-level network with max-min fair sharing (plan §3.4, §3.7).

Every active transfer is a :class:`Flow` crossing a list of links. Whenever
the set of flows (or a flow's demand cap) changes, rates are recomputed by
water-filling:

1. Among unfrozen flows, find the smallest of (a) the fair share
   ``remaining_capacity / unfrozen_flows`` over all links and (b) the
   smallest per-flow demand cap.
2. Freeze the flows that hit that limit at that rate and subtract their rate
   from every link they cross.
3. Repeat until every flow is frozen.

Layer-wise streaming (early binding) is modelled as a fluid. A streaming
flow follows a :class:`Production` schedule: a list of pieces, each "bytes
b0..b1 become available at a constant rate between t0 and t1" (each of the
model's layers takes an equal slice of a prefill step). Whole-prompt prefill
gives one piece; chunked prefill appends one piece per step the request takes
part in, each at its own rate. Gaps between pieces are allowed. A streaming flow can never send
bytes that do not exist yet:

* *backlogged* (sent < produced): behaves as a normal elastic flow;
* *caught up* (sent == produced, more to come): demand capped at the current
  production rate, which is 0 between pieces;
* once the schedule is final and its last piece has ended: a normal flow with
  whatever is left.

The fluid model ignores the ~1/n_layers tail (the last layer's KV can only be
sent after prefill ends). For 80 layers that is <=1.25% of prefill time when
rho >= 1; see ``tests/test_math_model.py``.

The network keeps a single pending timer for the earliest flow event
(completion, a streaming flow catching up with production, or a production
piece starting or ending) and re-arms it after every change. When the owner
appends a piece, it calls :meth:`Network.production_changed`.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Optional

from .engine import Engine, Event
from .topology import Link

INF = math.inf
TIME_TOL = 1e-9  # seconds; events this close together are processed together


class Production:
    """When a transfer's bytes become available. Pieces are appended in time
    order as prefill progresses; ``final`` is set with the last one."""

    __slots__ = ("size", "segs", "final")

    def __init__(self, size: float):
        self.size = float(size)
        self.segs: list[tuple[float, float, float, float]] = []  # (t0, t1, b0, b1)
        self.final = False

    def add(self, t0: float, t1: float, b0: float, b1: float, final: bool = False) -> None:
        if self.segs and t0 < self.segs[-1][1] - TIME_TOL:
            raise ValueError("production pieces must not overlap")
        self.segs.append((t0, t1, b0, b1))
        self.final = final

    def produced(self, t: float) -> float:
        out = 0.0
        for t0, t1, b0, b1 in self.segs:
            if t >= t1:
                out = b1  # piece finished
                continue
            if t > t0:
                return b0 + (b1 - b0) * (t - t0) / (t1 - t0)  # inside the piece
            break  # before this piece starts
        return out

    def rate_at(self, t: float) -> float:
        for t0, t1, b0, b1 in self.segs:
            if t0 - TIME_TOL <= t < t1 - TIME_TOL:
                return (b1 - b0) / (t1 - t0)
        return 0.0

    def next_break(self, t: float) -> float:
        for t0, t1, _, _ in self.segs:
            if t0 > t + TIME_TOL:
                return t0
            if t1 > t + TIME_TOL:
                return t1
        return INF

    def complete_by(self, t: float) -> bool:
        return self.final and (not self.segs or t >= self.segs[-1][1] - TIME_TOL)


class Flow:
    __slots__ = (
        "id", "links", "size", "sent", "rate", "cap", "on_done", "kind", "meta",
        "prod", "caught_up", "start_time", "end_time", "next_t", "next_kind",
    )

    # Hash by the network-assigned id (set before a flow enters any set), not
    # by memory address: set iteration order then depends only on the event
    # sequence, so results are identical across processes and pool workers.
    def __hash__(self) -> int:
        return self.id

    def __init__(
        self,
        links: list[Link],
        size: float,
        *,
        kind: str = "kv",
        cap: float = INF,
        on_done: Optional[Callable[["Flow"], None]] = None,
        prod: Optional[Production] = None,
        prod_start: Optional[float] = None,
        prod_end: Optional[float] = None,
        meta=None,
    ):
        if not links:
            raise ValueError("flow needs at least one link")
        self.id = -1
        self.links = links
        self.size = float(size)
        self.sent = 0.0
        self.rate = 0.0
        self.cap = float(cap)
        self.on_done = on_done
        self.kind = kind
        self.meta = meta
        if prod is None and prod_start is not None and prod_end is not None and prod_end > prod_start:
            # Convenience: one constant-rate window (whole-prompt prefill).
            prod = Production(size)
            prod.add(prod_start, prod_end, 0.0, size, final=True)
        self.prod = prod
        self.caught_up = False
        self.start_time = None
        self.end_time = None
        self.next_t = INF
        self.next_kind = None

    def producing(self, t: float) -> bool:
        """More bytes are still to come (or will be scheduled)."""
        return self.prod is not None and not self.prod.complete_by(t)

    def produced(self, t: float) -> float:
        if self.prod is None or self.prod.complete_by(t):
            return self.size
        return min(self.prod.produced(t), self.size)

    def prod_rate(self, t: float) -> float:
        return self.prod.rate_at(t) if self.prod is not None else INF

    def effective_cap(self, t: float) -> float:
        if self.caught_up and self.producing(t):
            return min(self.cap, self.prod.rate_at(t))
        return self.cap


class Network:
    def __init__(self, engine: Engine, links: Iterable[Link]):
        self.engine = engine
        self.links = list(links)
        self.flows: set[Flow] = set()
        self._next_id = 0
        self._last_t = 0.0
        self._timer: Optional[Event] = None
        self._touched: set[Link] = set()
        self.bytes_by_kind: dict[str, float] = {}
        self.recomputes = 0

    # --- public API --------------------------------------------------------
    def add_flow(self, flow: Flow) -> Flow:
        self.add_flows([flow])
        return flow

    def add_flows(self, flows: list[Flow]) -> None:
        """Add several flows with a single rate recomputation."""
        self._advance()
        now = self.engine.now
        for flow in flows:
            flow.id = self._next_id
            self._next_id += 1
            flow.start_time = now
            self.flows.add(flow)
            for link in flow.links:
                link.flows.add(flow)
        self._reallocate()

    def remove_flow(self, flow: Flow) -> None:
        self.remove_flows([flow])

    def remove_flows(self, flows: list[Flow]) -> None:
        self._advance()
        for flow in flows:
            if flow in self.flows:
                self._detach(flow)
        self._reallocate()

    def production_changed(self, flow: Flow) -> None:
        """The owner appended a production piece (or finalised the schedule)."""
        if flow not in self.flows:
            return
        self._advance()
        self._reallocate()

    def set_cap(self, flow: Flow, cap: float) -> None:
        self._advance()
        flow.cap = cap
        self._reallocate()

    # --- internals ---------------------------------------------------------
    def _detach(self, flow: Flow) -> None:
        self.flows.discard(flow)
        for link in flow.links:
            link.flows.discard(flow)
        flow.end_time = self.engine.now

    def _advance(self) -> None:
        now = self.engine.now
        dt = now - self._last_t
        if dt > 0:
            acc = self.bytes_by_kind
            for f in self.flows:
                if f.rate > 0:
                    sent = f.sent + f.rate * dt
                    lim = f.produced(now) if f.prod is not None else f.size
                    if sent > lim:
                        sent = lim
                    acc[f.kind] = acc.get(f.kind, 0.0) + (sent - f.sent)
                    f.sent = sent
        self._last_t = now

    def _reallocate(self) -> None:
        self._mark_caught_up()
        self._waterfill()
        self._mark_squeezed()
        self._arm_timer()

    def _mark_caught_up(self) -> None:
        """A streaming flow that has sent everything produced so far is caught
        up (this covers a flow that starts before any bytes exist)."""
        now = self.engine.now
        for f in self.flows:
            if not f.caught_up and f.producing(now):
                avail = f.produced(now)
                if avail - f.sent <= max(1.0, 1e-9 * f.size):
                    f.sent = max(f.sent, avail)
                    f.caught_up = True

    def _mark_squeezed(self) -> None:
        """A caught-up streaming flow allocated less than its production rate
        starts accumulating backlog again. Its cap was not binding, so
        clearing the flag does not change the allocation."""
        now = self.engine.now
        for f in self.flows:
            if f.caught_up and f.producing(now) and f.rate < f.prod.rate_at(now) * (1 - 1e-9):
                f.caught_up = False

    def _waterfill(self) -> None:
        self.recomputes += 1
        now = self.engine.now
        for link in self._touched:
            link.used = 0.0
        self._touched = set()
        flows = self.flows
        if not flows:
            return
        rem: dict[Link, float] = {}
        cnt: dict[Link, int] = {}
        capped = []
        for f in flows:
            f.rate = -1.0  # sentinel: unfrozen
            c = f.effective_cap(now)
            if c < INF:
                capped.append((c, f.id, f))
            for link in f.links:
                if link in cnt:
                    cnt[link] += 1
                else:
                    cnt[link] = 1
                    rem[link] = link.capacity
        capped.sort()
        ci = 0
        unfrozen = len(flows)

        def freeze(f: Flow, r: float) -> None:
            f.rate = r
            for link in f.links:
                rem[link] -= r
                cnt[link] -= 1

        while unfrozen:
            share = INF
            bottleneck = None
            for link, c in cnt.items():
                if c > 0:
                    s = rem[link] / c
                    if s < share:
                        share = s
                        bottleneck = link
            if share < 0:
                share = 0.0
            while ci < len(capped) and capped[ci][2].rate >= 0:
                ci += 1
            if ci < len(capped) and capped[ci][0] <= share:
                # Freezing a flow at a cap <= the minimum fair share can only
                # raise every link's share, so all such flows go in one pass.
                while ci < len(capped) and capped[ci][0] <= share:
                    f = capped[ci][2]
                    if f.rate < 0:
                        freeze(f, capped[ci][0])
                        unfrozen -= 1
                    ci += 1
                continue
            for f in bottleneck.flows:
                if f.rate < 0:
                    freeze(f, share)
                    unfrozen -= 1

        for link in rem:
            link.used = link.capacity - rem[link]
            self._touched.add(link)

    def _arm_timer(self) -> None:
        now = self.engine.now
        best = INF
        for f in self.flows:
            t, kind = INF, None
            if f.producing(now):
                nb = f.prod.next_break(now)  # production rate changes here
                if f.caught_up:
                    t, kind = nb, "break"
                else:
                    p = f.prod.rate_at(now)
                    backlog = f.produced(now) - f.sent
                    if f.rate > p:
                        t_catch = now + backlog / (f.rate - p)
                        t, kind = (t_catch, "catch") if t_catch < nb else (nb, "break")
                    else:
                        t, kind = nb, "break"
            elif f.size < INF and f.rate > 0:
                t, kind = now + (f.size - f.sent) / f.rate, "done"
            f.next_t, f.next_kind = t, kind
            if t < best:
                best = t
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if best < INF:
            self._timer = self.engine.at(best, self._on_timer)

    def _on_timer(self) -> None:
        self._timer = None
        self._advance()
        now = self.engine.now
        done: list[Flow] = []
        for f in self.flows:
            if f.next_t > now + TIME_TOL:
                continue
            if f.next_kind == "done":
                f.sent = f.size
                done.append(f)
            elif f.next_kind == "catch":
                f.sent = f.produced(now)
                f.caught_up = True
            elif f.next_kind == "break":
                if not f.producing(now):
                    # Schedule complete: from now on an ordinary flow.
                    f.caught_up = False
                    if f.size - f.sent <= max(1.0, 1e-9 * f.size):
                        f.sent = f.size
                        done.append(f)
        for f in done:
            self._detach(f)
        self._reallocate()
        for f in done:
            if f.on_done is not None:
                f.on_done(f)

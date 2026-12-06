# Approach: commitment-aware decode selection with fluid virtual queues.
#
# Problem found in the baselines: early bindings whose transfers have not
# started yet (request still queued for prefill) are invisible in the router
# view (view.nflows/used only see started flows; view.local_* is forgotten at
# the next snapshot). Early binding therefore herds onto one destination rack
# (code_70rps_chunk2048: 354 vs 666 GB per decode rack) and the destination
# rack downlink becomes the bottleneck. Late binding sees live flows and stays
# balanced, which is why it wins there.
#
# Fix: the router remembers its own commitments. For every network resource a
# KV transfer can cross (src NIC up, dst NIC down, src rack uplinks, dst rack
# downlinks, NVLink) it keeps a fluid queue of committed KV bytes that drains
# at the resource's estimated KV capacity. A committed transfer enters the
# queue at its estimated start time (prefill start for early binding, now for
# late). A candidate's delivery time is the max over its path resources of
# start + (projected backlog + kv) / capacity; exposed = delivery - prefill end.
# Decode choice minimises exposed + decode step cost (+ small tie-break on the
# destination-side backlog). Binding mode: early (streams during prefill).
from bisect import insort

from sim.policies.base import Policy

PREFILL_NET_AWARE = False # choose prefill instance by estimated KV arrival time (TTFT + network backlog)
PREFILL_TIE_TOL = 0.01    # ...but only among instances whose est. first-token time is within 1% of the best
DST_TIEBREAK = 0.2   # weight of destination-side delivery time (breaks ties when src dominates)


class _VQ:
    """Fluid queue of committed KV bytes on one resource. Each commitment is a
    piece (t0, t1, rate): its bytes become sendable uniformly over [t0, t1]
    (layer-wise production during prefill; t0 == t1 for an already-complete
    KV cache). The queue drains at ``cap`` whenever non-empty."""
    __slots__ = ("cap", "q", "t", "pend", "active", "r")

    def __init__(self, cap):
        self.cap = cap
        self.q = 0.0
        self.t = 0.0
        self.pend = []    # sorted (t0, t1, rate) not yet started
        self.active = []  # (t1, rate) started, still producing
        self.r = 0.0      # total inflow rate of active pieces

    def _run(self, until, mutate):
        q, t, cap, r = self.q, self.t, self.cap, self.r
        pend = self.pend
        active = self.active if mutate else list(self.active)
        i = 0
        while True:
            te = until
            if i < len(pend) and pend[i][0] < te:
                te = pend[i][0]
            for t1, _ in active:
                if t1 < te:
                    te = t1
            if te > t:
                q = max(q + (r - cap) * (te - t), 0.0)
                t = te
            # retire finished pieces, start due ones
            if active:
                keep = [a for a in active if a[0] > t]
                if len(keep) != len(active):
                    r = sum(a[1] for a in keep)
                    active[:] = keep
            while i < len(pend) and pend[i][0] <= t:
                t0, t1, rate = pend[i]
                i += 1
                if t1 <= t0:
                    q += rate          # instantaneous piece: rate holds the bytes
                else:
                    active.append((t1, rate))
                    r += rate
            if t >= until:
                break
        if mutate:
            del pend[:i]
            self.q, self.t, self.r = q, t, r
        return q

    def advance(self, now):
        if now > self.t:
            self._run(now, True)

    def project(self, s):
        """Backlog (bytes produced but not yet drained) at future time s."""
        if s <= self.t:
            return self.q
        return self._run(s, False)

    def add(self, t0, t1, b):
        if t1 <= t0:
            if t0 <= self.t:
                self.q += b
            else:
                insort(self.pend, (t0, t0, b))
            return
        rate = b / (t1 - t0)
        if t0 <= self.t:   # already started: count what would have been produced so far
            done = rate * (self.t - t0)
            self.q += min(done, b)
            if t1 > self.t:
                self.active.append((t1, rate))
                self.r += rate
        else:
            insort(self.pend, (t0, t1, rate))


class NewPolicy(Policy):
    name = "engram"

    def __init__(self, sim, cfg):
        super().__init__(sim, cfg)
        net = cfg["network"]
        cl = cfg["cluster"]
        nic = float(net["nic_gbps"]) * 1e9 / 8
        self.nic_cap = nic * float(net["kv_nics_per_instance"])
        rack_total = int(cl["servers_per_rack"]) * nic * float(net["nics_per_server"]) / float(net["oversubscription"])
        bg = float(cfg["background"]["load"])
        self.core_cap = rack_total * max(1.0 - bg, 0.05)
        self.nv_cap = float(net["nvlink_GBps"]) * 1e9
        self.flow_cap = self.router.flow_cap
        self.vq = {}
        self.topo = sim.topo

    # --- resources -----------------------------------------------------------
    def _q(self, key):
        q = self.vq.get(key)
        if q is None:
            kind = key[0]
            cap = self.nic_cap if kind in ("nu", "nd") else self.core_cap if kind in ("ru", "rd") else self.nv_cap
            q = self.vq[key] = _VQ(cap)
            q.t = self.sim.engine.now
        return q

    def _path(self, a, b):
        """(src-side keys, dst-side keys) of resources on the a->b path."""
        topo = self.topo
        kind = topo.path_kind(a, b)
        if kind == "server":
            return (("nv", topo.server_of(a)),), ()
        if kind == "rack":
            return (("nu", a),), (("nd", b),)
        return (("nu", a), ("ru", topo.rack_of(a))), (("nd", b), ("rd", topo.rack_of(b)))

    # --- scoring -------------------------------------------------------------
    def _choose(self, req, view, start, span):
        now = self.sim.engine.now
        kv = self.sim.perf.kv_bytes(req.prompt_tokens)
        proj = {}
        base = start + max(span, kv / self.flow_cap)

        def fin(key):
            f = proj.get(key)
            if f is None:
                q = self._q(key)
                q.advance(now)
                f = proj[key] = start + (q.project(start) + kv) / q.cap
            return f

        best, best_cost, best_fin = None, float("inf"), base
        n = len(self.sim.decode)
        for dec in self.sim.decode:
            src, dst = self._path(req.prefill_inst, dec.inst)
            f_src = max([fin(k) for k in src], default=start)
            f_dst = max([fin(k) for k in dst], default=start)
            f = max(base, f_src, f_dst)
            cost = (f - (start + span)) + self.router.decode_cost(view, dec, req)
            cost += DST_TIEBREAK * max(f_dst - start, 0.0)
            cost += 1e-9 * ((dec.idx - req.id) % n)
            if cost < best_cost:
                best, best_cost, best_fin = dec, cost, f
        return best, kv, best_fin

    def _commit(self, req, dec, kv, start, span):
        src, dst = self._path(req.prefill_inst, dec.inst)
        for k in src + dst:
            self._q(k).add(start, start + span, kv)

    # --- hooks ---------------------------------------------------------------
    def choose_prefill(self, req):
        """Pick the prefill instance minimising estimated KV-arrival time at the
        decode side: prefill start + span, or later if the source NIC / rack
        uplink backlog (or the best destination rack) cannot drain it by then."""
        if not PREFILL_NET_AWARE:
            return super().choose_prefill(req)
        now = self.sim.engine.now
        kv = self.sim.perf.kv_bytes(req.prompt_tokens)
        n = len(self.sim.prefill)
        topo = self.topo
        dst_keys = {}
        for dec in self.sim.decode:
            dst_keys.setdefault(topo.rack_of(dec.inst), dec.inst)
        fins = [(p.est_finish(now, req.prompt_tokens), p) for p in self.sim.prefill]
        lim = min(f for f, _ in fins) * (1.0 + PREFILL_TIE_TOL) + 1e-9
        best, best_key = None, None
        for fin_t, p in fins:
            if fin_t > lim:
                continue   # never trade TTFT for a (model-estimated) network gain
            span = p.est_span(now, req.prompt_tokens)
            start = now + max(fin_t - span, 0.0)
            arrive = start + max(span, kv / self.flow_cap)
            f_dst_best = float("inf")
            f_src = start
            for rb, d_inst in dst_keys.items():
                src, dst = self._path(p.inst, d_inst)
                fs = max([self._fin(k, start, kv, now) for k in src], default=start)
                fd = max([self._fin(k, start, kv, now) for k in dst], default=start)
                if max(fs, fd) < f_dst_best:
                    f_dst_best = max(fs, fd)
            key = (max(arrive, f_dst_best), fin_t, (p.idx - req.id) % n)
            if best_key is None or key < best_key:
                best, best_key = p, key
        return best

    def _fin(self, key, start, kv, now):
        q = self._q(key)
        q.advance(now)
        return start + (q.project(start) + kv) / q.cap

    def on_arrival(self, req, view):
        now = self.sim.engine.now
        p = self.sim.prefill_by_inst[req.prefill_inst]
        span = req.est_span = self.prefill_span(req)
        start = now + max(p.est_finish(now, req.prompt_tokens) - span, 0.0)
        dec, kv, f = self._choose(req, view, start, span)
        self._commit(req, dec, kv, start, span)
        self._record(req, kv / max(f - start, 1e-9), span)
        return dec

    def on_prefill_done(self, req, view):
        now = self.sim.engine.now
        dec, kv, f = self._choose(req, view, now, 0.0)
        self._commit(req, dec, kv, now, 0.0)
        self._record(req, kv / max(f - now, 1e-9), req.prefill_time)
        return dec

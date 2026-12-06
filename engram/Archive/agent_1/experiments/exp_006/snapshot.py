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

PREFILL_NET_AWARE = True  # choose prefill instance by estimated KV arrival time (TTFT + network backlog)
PREFILL_TIE_TOL = 0.01    # ...but only among instances whose est. first-token time is within 1% of the best
DST_TIEBREAK = 0.2   # weight of destination-side delivery time (breaks ties when src dominates)


class _VQ:
    """Fluid queue of committed bytes on one resource."""
    __slots__ = ("cap", "q", "t", "pend")

    def __init__(self, cap):
        self.cap = cap
        self.q = 0.0
        self.t = 0.0
        self.pend = []   # sorted (start, bytes) not yet entered

    def advance(self, now):
        pend = self.pend
        q, t, cap = self.q, self.t, self.cap
        i = 0
        while i < len(pend) and pend[i][0] <= now:
            s, b = pend[i]
            if s > t:
                q = max(q - cap * (s - t), 0.0)
                t = s
            q += b
            i += 1
        if i:
            del pend[:i]
        if now > t:
            q = max(q - cap * (now - t), 0.0)
            t = now
        self.q, self.t = q, t

    def project(self, s):
        """Backlog at future time s (>= self.t), including pending entries."""
        q, t, cap = self.q, self.t, self.cap
        for st, b in self.pend:
            if st > s:
                break
            if st > t:
                q = max(q - cap * (st - t), 0.0)
                t = st
            q += b
        if s > t:
            q = max(q - cap * (s - t), 0.0)
        return q

    def add(self, s, b):
        if s <= self.t:
            self.q += b
        else:
            insort(self.pend, (s, b))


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

    def _commit(self, req, dec, kv, start):
        src, dst = self._path(req.prefill_inst, dec.inst)
        for k in src + dst:
            self._q(k).add(start, kv)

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
        self._commit(req, dec, kv, start)
        self._record(req, kv / max(f - start, 1e-9), span)
        return dec

    def on_prefill_done(self, req, view):
        now = self.sim.engine.now
        dec, kv, f = self._choose(req, view, now, 0.0)
        self._commit(req, dec, kv, now)
        self._record(req, kv / max(f - now, 1e-9), req.prefill_time)
        return dec

# Agent 3: throughput-aware prefill dispatch. Among the allowed instances pick the one minimising
#   own first-token time + (prompts in the pending batch it joins + mu) x busy time it adds,
#   mu = EFF_WEIGHT x arrival rate x current backlog / N  (future arrivals the added busy time delays).
# With no backlog mu = 0 and this is plain least first-token time. In a burst it favours joining a
# pending batch (one forward pass for several prompts: fixed cost and cross-prompt attention saved)
# over starting a lone batch, raising prefill throughput exactly when the queue is long.
#
# Approach (agent 2): size-aware prefill dispatch + agent 1's commitment-aware early binding.
#
# Prefill queueing dominates second-token latency wherever headroom is left
# (code_40/pd/flowcap: 70-85% of latency; code_70/chunk: ~50%). The Azure code
# trace is bursty and heavy-tailed: prompts <= 512 tokens are 26% of requests
# but 2.5% of prefill work. Per-instance queues are FIFO and dispatch happens on
# arrival, so the only way to let small prompts skip a burst backlog is to keep
# big prompts off some instances: a static reserve of floor(N/8) prefill
# instances (spread over racks) only takes prompts in the bottom (k/N)/2 of
# recent prefill work (online work-quantile over the last 1000 prompts), so the
# reserved queues stay short. Small prompts pick least first-token time over
# all instances. Work conservation: a big prompt may also use a reserved
# instance if it would finish there within RESERVE_SLACK x the wait it faces on
# its best eligible instance. Result: small prompts' queueing ~1.5 s -> ~0.1 s,
# mean -10..-17% on the queue-bound scenarios, p99 +3..6% (the reserved
# instances hold <= slack x the unreserved backlog at burst peaks).
#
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
#
# Extras (agent 1, exp_013/017):
# * INFLOW_MODEL=False: a commitment's whole KV enters the queue at transfer
#   start (in the saturated regime where the VQ matters, a streaming flow is
#   backlogged and behaves like a bulk flow); better than rate-limited inflow
#   on the code_* scenarios.
# * When the transfer starts within VIEW_HORIZON (no prefill queue), the
#   delivery estimate is also bounded by router.path_bw(view) (the view then
#   sees the started flows, spine-level load and bg bursts the VQ cannot).
# * Prefill wait/span estimated by replaying the instance's FIFO batching
#   (whole-prompt mode) rather than costing the queue as one prompt.
# * Safety net: if every decode candidate lacks free KV memory, defer to late
#   binding (never triggers on the dev suite).
from bisect import insort
from collections import deque

from sim.policies.base import Policy

EXACT_PREFILL_EST = True  # replay FIFO prefill batching for wait/span estimates (whole-prompt mode)
USE_VIEW_BW = True        # also bound delivery time by the view's path-bandwidth estimate
VIEW_HORIZON = 0.25       # s; ...only when the transfer starts within this (no long prefill queue)
INFLOW_MODEL = False      # True: committed bytes enter the VQ at production rate over the prefill span;
                          # False: all at transfer start (a backlogged stream behaves like a bulk flow)
RESERVE_FRAC = 0.125  # fraction of prefill instances reserved for small prompts (0 = plain least-finish-time)
RESERVE_SLACK = 0.5  # big prompts may use a reserved instance if they finish there within this x their unreserved wait
NET_SLACK = False     # big prompts take the latest-finishing instance that does not delay their network delivery
BIG_U = 0.5           # ...prompts whose work-quantile is >= this (the larger prompts carrying half the work)
NET_TOL = 0.02        # ...instances whose second-token estimate is within this fraction of the best
PRIORITY_MARGIN = 1e9  # max lag (in full-batch prefill times) of reserved backlog behind the unreserved wait
RES_OFF = 1           # index offset of the reserved set (arbitrary; only moves the ECMP lottery, see notes)
RESERVE_TIERS = 1     # number of nested reserve tiers
SMALL_LOAD = 0.5      # tier k takes prompts in the bottom k*(reserved share)*SMALL_LOAD of recent prefill work
SIZE_WINDOW = 1000  # recent prompts used for the work-quantile estimate
RACK_TIEBREAK = "joint" # break exact prefill ties by source-rack committed KV backlog
SAT_SLACK = 0.25      # wild card: scale RESERVE_SLACK by this while the prefill racks' uplinks are saturated (1 = off)
SAT_SIGNAL = "vq"     # "vq": committed KV backlog on the prefill racks' uplinks > one full prefill batch time;
                      # "view": view utilisation of those uplinks >= SAT_UTIL
SAT_BATCHES = 1.0     # ...threshold in full-batch prefill times (T(max_batch_tokens) ~ 0.94 s)
SAT_UTIL = 0.95       # ...view utilisation (KV + background) that counts as saturated
TIE_TOL = 0.0         # near-tie window (fraction of the prompt's prefill span) for the joint tie-break
EFF_WEIGHT = 0.0      # throughput-aware dispatch: weight of (future arrivals delayed) x (busy time added); 0 = agent 2
RATE_WIN = 1.0        # s; window for the arrival-rate estimate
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
        self._last_mem_short = False
        self.n_deferred = 0
        self._win = deque()
        self._win_sum = 0.0
        self.n_small = 0
        self.n_spill = 0
        self._lv = None
        self._all_cross = {}
        self._arr = deque()
        self._uplinks = None
        self.n_netslack = 0
        self._margin_unit = sim.perf.prefill_time(int(cfg["instances"]["prefill_max_batch_tokens"]))
        self._margin = PRIORITY_MARGIN * self._margin_unit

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

        # The view describes links now; trust it only if the transfer starts soon.
        use_view = USE_VIEW_BW and (start - now) <= VIEW_HORIZON
        best, best_cost, best_fin, best_dc = None, float("inf"), base, 0.0
        n = len(self.sim.decode)
        for dec in self.sim.decode:
            src, dst = self._path(req.prefill_inst, dec.inst)
            f_src = max([fin(k) for k in src], default=start)
            f_dst = max([fin(k) for k in dst], default=start)
            f = max(base, f_src, f_dst)
            if use_view:
                # Started flows and background as the (stale) view sees them, at the
                # per-link fair-share/idle estimate; the VQ covers what the view
                # cannot see yet (bound transfers that have not started).
                f = max(f, start + kv / self.router.path_bw(view, req.prefill_inst, dec.inst))
            dc = self.router.decode_cost(view, dec, req)
            cost = (f - (start + span)) + dc
            cost += DST_TIEBREAK * max(f_dst - start, 0.0)
            cost += 1e-9 * ((dec.idx - req.id) % n)
            if cost < best_cost:
                best, best_cost, best_fin, best_dc = dec, cost, f, dc
        self._last_mem_short = best_dc >= self.router.mem_penalty
        self._last_cost = best_cost
        return best, kv, best_fin

    def _commit(self, req, dec, kv, start, span):
        src, dst = self._path(req.prefill_inst, dec.inst)
        end = start + span if INFLOW_MODEL else start
        for k in src + dst:
            self._q(k).add(start, end, kv)

    # --- hooks ---------------------------------------------------------------
    def _prefill_est(self, p, now, n):
        """(start, span) of a new n-token prompt sent to prefill instance p.
        Whole-prompt mode: replay the instance's FIFO batching exactly (batches
        of queued prompts up to max_batch_tokens, timed with prefill_time_batch)
        instead of costing the whole queue as one giant prompt. Chunked mode:
        the instance's own step-based estimate."""
        self._dbusy = 0.0   # busy time this prompt adds to the instance
        self._nmem = 0      # prompts already in the pending batch it would join
        if p.chunk is not None or not EXACT_PREFILL_EST:
            span = p.est_span(now, n)
            return now + max(p.est_finish(now, n) - span, 0.0), span
        perf = self.sim.perf
        t = now + (max(p.busy_until - now, 0.0) if p.busy else 0.0)
        lens = [r.prompt_tokens for r in p.queue] + [n]
        cap = p.max_batch_tokens
        i = 0
        while True:
            batch = [lens[i]]
            tok = lens[i]
            i += 1
            while i < len(lens) and tok + lens[i] <= cap:
                batch.append(lens[i])
                tok += lens[i]
                i += 1
            dt = perf.prefill_time_batch(batch)
            if i >= len(lens):
                # Externality: if the new prompt joined a pending batch, every prompt
                # already in it finishes later by the batch's extra time.
                m = len(batch) - 1
                self._dbusy = dt - perf.prefill_time_batch(batch[:-1]) if m else dt
                self._nmem = m
                return t, dt
            t += dt

    def _work_share_below(self, w):
        """Fraction of recent prefill work (seconds) belonging to prompts smaller than w."""
        tot = self._win_sum
        if tot <= 0.0:
            return 0.0
        return sum(x for x in self._win if x < w) / tot

    def _levels(self, n):
        """Static reserve tiers: RESERVE_TIERS groups of max(1, round(n * RESERVE_FRAC))
        prefill instances, spread over the index range (hence over racks). Tier k
        (1-based) accepts prompts whose work-quantile u < k * RESERVE_FRAC * SMALL_LOAD;
        the remaining instances (level 0) accept everything."""
        lv = [0] * n
        # floor: never withhold more than RESERVE_FRAC of the pool (no reserve below 8 instances)
        k = int(n * RESERVE_FRAC + 1e-9) if RESERVE_FRAC > 0 and n > 1 else 0
        tiers = min(RESERVE_TIERS, (n - 1) // k) if k else 0
        m = k * tiers
        for j in range(m):
            lv[(int(j * n / m) + RES_OFF) % n] = 1 + (j % tiers)
        self._step = (k / n) * SMALL_LOAD if k else 0.0   # work-quantile width of one tier
        return lv

    def choose_prefill(self, req):
        """Size-aware dispatch (SRPT emulation through placement). Per-instance
        queues are FIFO, so the only way to let small prompts skip a burst
        backlog is to keep big prompts off some instances: reserved tiers of
        prefill instances take only prompts in the bottom k * RESERVE_FRAC *
        SMALL_LOAD of recent prefill work (work share below the tier's capacity
        share, so the reserved queues stay short). Work conservation: a prompt
        may still use a reserved instance it is not eligible for if it would
        finish there within RESERVE_SLACK x the wait it faces on its best
        eligible instance. Among allowed instances: least estimated first-token
        time (exact FIFO-batching replay)."""
        now = self.sim.engine.now
        n = len(self.sim.prefill)
        w = self.sim.perf.prefill_time(req.prompt_tokens)
        u = self._work_share_below(w)
        self._win.append(w)
        self._win_sum += w
        if len(self._win) > SIZE_WINDOW:
            self._win_sum -= self._win.popleft()
        if self._lv is None:
            self._lv = self._levels(n)
        lv = self._lv
        step = self._step
        est, dbusy, nmem = {}, {}, {}
        for p in self.sim.prefill:
            est[p.idx] = self._prefill_est(p, now, req.prompt_tokens)
            dbusy[p.idx] = self._dbusy
            nmem[p.idx] = self._nmem
        # Throughput-aware cost: busy time added to an instance delays the prompts in the
        # batch it joins and, while the system is backlogged, every future arrival by
        # ~dbusy/N each: about lam * W of them arrive before the current backlog W drains.
        arr = self._arr
        arr.append(now)
        while arr and arr[0] < now - RATE_WIN:
            arr.popleft()
        backlog = max(min(e[0] for e in est.values()) - now, 0.0)
        mu = EFF_WEIGHT * (len(arr) / RATE_WIN) * backlog / n
        elig = [p for p in self.sim.prefill if lv[p.idx] == 0 or u < lv[p.idx] * step]
        cands = elig
        if len(elig) < n and RESERVE_SLACK > 0:
            wait = min(est[p.idx][0] for p in elig) - now
            if wait > 0:
                # Capped priority margin: reserved backlog may lag the unreserved wait by
                # at most PRIORITY_MARGIN full-batch times (bounds the capacity left idle
                # on reserved instances when a large burst ends -> the p99 cost).
                slack = RESERVE_SLACK
                if SAT_SLACK < 1.0 and self._src_saturated():
                    # Source uplinks saturated: big prompts' tail is set by the network drain, not
                    # by their prefill slot, so withhold more reserved capacity for small prompts.
                    slack *= SAT_SLACK
                lim = now + max(slack * wait, wait - self._margin)
                eset = {p.idx for p in elig}
                extra = [p for p in self.sim.prefill if p.idx not in eset
                         and est[p.idx][0] + est[p.idx][1] <= lim]
                self.n_spill += bool(extra)
                cands = elig + extra
        if NET_SLACK and u >= BIG_U:
            # Network slack (pipeline SRPT): a big prompt whose KV will queue in the
            # source-side network anyway gains nothing from an early prefill slot. Its
            # second-token estimate is max(first token, network delivery); among the
            # instances within NET_TOL of the best estimate, take the LATEST finishing
            # one, leaving the short queues to prompts that can use them.
            kv = self.sim.perf.kv_bytes(req.prompt_tokens)
            e2 = {}
            for p in cands:
                start, span = est[p.idx]
                e2[p.idx] = max(start + span, self._net_src(p, start, span, kv))
            m2 = min(e2.values())
            tol = m2 + NET_TOL * (m2 - now)
            ok = [p for p in cands if e2[p.idx] <= tol]
            self.n_netslack += sum(1 for p in ok if est[p.idx][0] + est[p.idx][1] > m2 - 1e-9) > 0
            return max(ok, key=lambda p: (sum(est[p.idx]), -((p.idx - req.id) % n)))
        best, best_key = None, None
        for p in cands:
            start, span = est[p.idx]
            key = (start + span + (nmem[p.idx] + mu) * dbusy[p.idx] if EFF_WEIGHT > 0 else start + span,
                   (p.idx - req.id) % n)
            if best_key is None or key < best_key:
                best, best_key = p, key
        if RACK_TIEBREAK:
            # Exact first-token ties (idle instances, or equal step counts in chunked mode):
            # instead of index order, take the source rack with the least committed KV backlog
            # (VQ of its uplinks) -- equalises the number of KV flows sharing each source rack.
            f0 = best_key[0]
            tol = 1e-9 + TIE_TOL * est[best.idx][1]
            ties = [p for p in cands if est[p.idx][0] + est[p.idx][1] <= f0 + tol]
            racks = {self.topo.rack_of(p.inst) for p in ties}
            if len(racks) > 1 and RACK_TIEBREAK == "joint":
                # Score each tied instance by the binding cost it would get (VQ delivery,
                # decode cost, destination term), i.e. choose (prefill, decode) jointly.
                view = self.router.view()
                saved = req.prefill_inst
                sc = {}
                for p in ties:
                    req.prefill_inst = p.inst
                    self._choose(req, view, *est[p.idx])
                    sc[p.idx] = self._last_cost + (est[p.idx][0] + est[p.idx][1] - f0)
                req.prefill_inst = saved
                best = min(ties, key=lambda p: (sc[p.idx], (p.idx - req.id) % n))
            elif len(racks) > 1:
                bl = {}
                for r in racks:
                    q = self._q(("ru", r))
                    q.advance(now)
                    bl[r] = q.project(est[best.idx][0])
                best = min(ties, key=lambda p: (bl[self.topo.rack_of(p.inst)], (p.idx - req.id) % n))
        return best

    def _src_saturated(self):
        """Is the network the slower pipeline stage right now? SAT_SIGNAL "vq": the router's own
        committed-but-undelivered KV on the prefill racks' uplinks (VQ) would take longer to drain
        than one full prefill batch. "view": the view's uplink utilisation (KV + background)."""
        if SAT_SIGNAL == "vq":
            now = self.sim.engine.now
            racks = {self.topo.rack_of(p.inst) for p in self.sim.prefill
                     if self._all_cross_of(p)}
            if not racks:
                return False
            d = []
            for r in racks:
                q = self._q(("ru", r))
                q.advance(now)
                d.append(q.project(now) / q.cap)
            return sum(d) / len(d) >= SAT_BATCHES * self._margin_unit
        if self._uplinks is None:
            self._uplinks = []
            seen = set()
            for p in self.sim.prefill:
                r = self.topo.rack_of(p.inst)
                if r in seen:
                    continue
                d = next((d for d in self.sim.decode if self.topo.rack_of(d.inst) != r), None)
                if d is None:
                    continue
                seen.add(r)
                self._uplinks.append(self.router._est_links(p.inst, d.inst)[2:2 + self.topo.n_spines])
        if not self._uplinks:
            return False
        view = self.router.view()
        u = [sum(view.used[l.idx] for l in ls) / sum(l.capacity for l in ls) for ls in self._uplinks]
        return sum(u) / len(u) >= SAT_UTIL

    def _all_cross_of(self, p):
        if self._all_cross.get(p.inst) is None:
            self._all_cross[p.inst] = all(self.topo.path_kind(p.inst, d.inst) == "cross"
                                          for d in self.sim.decode)
        return self._all_cross[p.inst]

    def _net_src(self, p, start, span, kv):
        """FIFO-fluid estimate of when the source side (NIC, and rack uplinks if every
        decode target is cross-rack) has delivered this prompt's KV, transfer starting
        at `start`."""
        now = self.sim.engine.now
        f = start + max(span, kv / self.flow_cap)
        keys = [("nu", p.inst)]
        if self._all_cross.get(p.inst) is None:
            self._all_cross[p.inst] = all(self.topo.path_kind(p.inst, d.inst) == "cross"
                                          for d in self.sim.decode)
        if self._all_cross[p.inst]:
            keys.append(("ru", self.topo.rack_of(p.inst)))
        for k in keys:
            q = self._q(k)
            q.advance(now)
            f = max(f, start + (q.project(start) + kv) / q.cap)
        return f

    def on_arrival(self, req, view):
        now = self.sim.engine.now
        p = self.sim.prefill_by_inst[req.prefill_inst]
        start, span = self._prefill_est(p, now, req.prompt_tokens)
        req.est_span = span
        dec, kv, f = self._choose(req, view, start, span)
        if self._last_mem_short:
            # Every candidate lacks free KV memory: an early binding would sit in a
            # decode memory queue (and hold memory through prefill queueing once
            # granted). Defer; bind with the freshest view after prefill.
            self.n_deferred += 1
            return None
        self._commit(req, dec, kv, start, span)
        self._record(req, kv / max(f - start, 1e-9), span)
        return dec

    def on_prefill_done(self, req, view):
        now = self.sim.engine.now
        dec, kv, f = self._choose(req, view, now, 0.0)
        self._commit(req, dec, kv, now, 0.0)
        self._record(req, kv / max(f - now, 1e-9), req.prefill_time)
        return dec

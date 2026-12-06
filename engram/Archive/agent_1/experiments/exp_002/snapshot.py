# Reference copy of plain early binding (sim/policies/early.py), run only to get per-request CSVs for analysis.
from sim.policies.base import Policy


class NewPolicy(Policy):
    name = "engram"

    def on_arrival(self, req, view):
        t_pf = req.est_span = self.prefill_span(req)
        dec, bw = self.router.best_decode(view, req, overlap=t_pf)
        self._record(req, bw, t_pf)
        return dec

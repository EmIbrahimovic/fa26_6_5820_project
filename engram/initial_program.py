# Baseline: the project's threshold / hybrid binding policy.
# On arrival, estimate rho for the best early candidate,
#     rho_hat = estimated path bandwidth / (KV bytes / estimated prefill span)
# and bind early iff rho_hat >= THETA; otherwise wait and bind late, after
# prefill, with the freshest view. Decode choice in both cases is
# router.best_decode (estimated exposed transfer + decode step cost).
from sim.policies.base import Policy

THETA = 1.0


class NewPolicy(Policy):
    name = "engram"

    def on_arrival(self, req, view):
        t_pf = req.est_span = self.prefill_span(req)
        dec, bw = self.router.best_decode(view, req, overlap=t_pf)
        rho = bw / (self.sim.perf.kv_bytes(req.prompt_tokens) / t_pf)
        if rho >= THETA:
            self._record(req, bw, t_pf)
            return dec  # bind early: stream KV layer by layer during prefill
        return None     # bind late: on_prefill_done picks the decode instance

    # on_prefill_done (inherited): dec, bw = router.best_decode(view, req, overlap=0)

"""Closed-form latency model (plan §4) and a plot of where early binding
stops paying off.

  late : second token ~= T_pf + KV/B + decode_step
  early: second token ~= T_pf + max(0, KV/B - T_pf) + decode_step
  rho   = B / (KV / T_pf)

When does late binding win? Early and late may end up on paths with different
bandwidth (late picks with fresher information). With rho_e and rho_l the rho
of each policy's path, and the same decode step,

  early exposed = T_pf * max(1/rho_e - 1, 0)
  late exposed  = T_pf / rho_l

so late wins iff rho_l > rho_e / (1 - rho_e) (never when rho_e >= 1), i.e. its
path must be at least 1 / (1 - rho_e) times faster than early's. rho < 1 is
not enough on its own: at rho_e = 0.5 late needs twice early's bandwidth; at
rho_e = 0.25, a third more. Binding at prefill start (``jit``) follows the
early formula, with the bandwidth of a path chosen at prefill start.

Usage: python -m analysis.math_model   (writes reports/figures/math_model.png)
"""
from __future__ import annotations

from pathlib import Path

from sim.profiles import PerfModel


def predict_second_token(perf: PerfModel, prompt: int, bw: float, policy: str) -> float:
    t_pf = perf.prefill_time(prompt)
    xfer = perf.kv_bytes(prompt) / bw
    step = perf.decode_iter_time(1, prompt + 1)
    if policy == "late":
        return t_pf + xfer + step
    return t_pf + max(0.0, xfer - t_pf) + step


def rho(perf: PerfModel, prompt: int, bw: float) -> float:
    return bw / (perf.kv_bytes(prompt) / perf.prefill_time(prompt))


def late_win_rho(rho_early: float) -> float:
    """The rho late binding's path must exceed to beat early binding whose
    path has ``rho_early`` (same decode step). Infinite when rho_early >= 1:
    early then hides the whole transfer and late cannot win on transfer time."""
    if rho_early >= 1.0:
        return float("inf")
    return rho_early / (1.0 - rho_early)


def late_win_bw_ratio(rho_early: float) -> float:
    """Same condition as a bandwidth ratio: late wins iff B_late / B_early
    exceeds this."""
    if rho_early >= 1.0:
        return float("inf")
    return 1.0 / (1.0 - rho_early)


def late_beats_early(t_pf: float, kv: float, bw_early: float, bw_late: float,
                     decode_early: float = 0.0, decode_late: float = 0.0) -> bool:
    """General form: exposed transfer plus decode step, each policy on its own
    path and decode instance. Late wins iff its total is strictly smaller."""
    early = max(kv / bw_early - t_pf, 0.0) + decode_early
    late = kv / bw_late + decode_late
    return late < early


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sim.config import ROOT, load_config

    cfg = load_config()
    perf = PerfModel(cfg, ROOT)
    out = ROOT / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)

    prompts = [1024, 4096, 16384, 65536]
    gbps = [2 ** k for k in range(0, 10)]  # 1 .. 512 Gb/s
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for p in prompts:
        bw = [g * 1e9 / 8 for g in gbps]
        gain = [predict_second_token(perf, p, b, "late") - predict_second_token(perf, p, b, "early") for b in bw]
        axes[0].plot(gbps, [g * 1000 for g in gain], marker="o", label=f"{p} tok")
        axes[1].plot(gbps, [rho(perf, p, b) for b in bw], marker="o", label=f"{p} tok")
    axes[0].set(xscale="log", yscale="log", xlabel="KV path bandwidth (Gb/s)",
                ylabel="late - early, 2nd token (ms)", title="Overlap benefit of early binding")
    axes[1].axhline(1, color="grey", ls="--")
    axes[1].set(xscale="log", yscale="log", xlabel="KV path bandwidth (Gb/s)", ylabel="rho",
                title="rho = B / KV production rate")
    re = [i / 100 for i in range(5, 96)]
    axes[2].plot(re, [late_win_bw_ratio(r) for r in re], label="late wins above the curve")
    axes[2].set(yscale="log", xlabel="rho of early binding's path",
                ylabel="B_late / B_early needed", title="When late binding wins")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "math_model.png", dpi=130)
    print("KV production rate (Gb/s) by prompt length:")
    for p in [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]:
        r = perf.kv_bytes(p) / perf.prefill_time(p)
        print(f"  {p:>6} tok: T_pf={perf.prefill_time(p):7.3f}s  KV={perf.kv_bytes(p) / 1e9:6.2f} GB  "
              f"rate={r * 8 / 1e9:6.1f} Gb/s")
    print("Late binding wins only if its path is this much faster than early's:")
    for r in [0.1, 0.25, 0.5, 0.75, 0.9]:
        print(f"  rho_early={r:4.2f}: rho_late > {late_win_rho(r):5.2f}  (B_late/B_early > {late_win_bw_ratio(r):5.2f})")
    print("wrote", out / "math_model.png")


if __name__ == "__main__":
    main()

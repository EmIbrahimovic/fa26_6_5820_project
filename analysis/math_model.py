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

Decode memory (the other side of the trade). A request reserves decode KV
memory for prompt + output tokens when it binds and keeps it until its last
decode step. With x = KV/B, T_dec = (output - 1) * decode step, T_q the
prefill queueing time, and no wait for memory, the reservation is held for

  late    : x + T_dec
  early   : T_q + T_pf + max(x - T_pf, 0) + T_dec
  jit     : T_pf + max(x - T_pf, 0) + T_dec
  deadline: margin * x + T_dec   (or as jit when margin * x >= T_pf)

By Little's law the decode memory a cluster needs at a given load scales with
mean memory-time (reservation x hold time), so early / late memory-time is
how much more decode memory early binding needs for the same load. For long
prompts with short outputs T_pf dominates and the ratio is large, while the
transfer early binding hides (x) is small on a fast path.

Usage: python -m analysis.math_model
  writes reports/figures/math_model.png and reports/figures/memory_time.png,
  and prints the per-trace memory-time table (needs data/traces, see
  data/download.sh; traces that are missing are skipped).
"""
from __future__ import annotations

from pathlib import Path

from sim.profiles import PerfModel

# A busy decode iteration: the decode table gives 37 ms at batch 32 and 52 ms
# at batch 64 (Llama-70B, H100 TP=4).
DECODE_STEP_S = 0.040
HOLD_POLICIES = ("early", "jit", "deadline", "late")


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


def hold_time(perf: PerfModel, prompt: int, output: int, bw: float, policy: str,
              queue: float = 0.0, step: float = DECODE_STEP_S, margin: float = 1.5) -> float:
    """Seconds a request keeps its decode KV reservation, from binding to its
    last decode step, assuming memory is granted at once. ``output`` counts
    the first token (made by prefill), so decode runs ``output - 1`` steps."""
    t_pf = perf.prefill_time(prompt)
    x = perf.kv_bytes(prompt) / bw
    exposed = max(x - t_pf, 0.0)
    t_dec = (output - 1) * step
    if policy == "late":
        return x + t_dec
    if policy == "early":
        return queue + t_pf + exposed + t_dec
    if policy == "deadline" and margin * x < t_pf:
        return margin * x + t_dec
    if policy in ("jit", "deadline"):  # deadline on a slow path binds at prefill start
        return t_pf + exposed + t_dec
    raise ValueError(f"unknown policy {policy!r}")


def memory_time(perf: PerfModel, prompt: int, output: int, bw: float, policy: str, **kw) -> float:
    """Decode memory-time in byte-seconds: the reservation (KV of prompt +
    output tokens) times how long it is held."""
    return perf.kv_bytes(prompt + output) * hold_time(perf, prompt, output, bw, policy, **kw)


def trace_memory_table(perf: PerfModel, rows, bw: float, **kw) -> dict:
    """Aggregate memory-time of each policy relative to late binding over a
    trace's (prompt, output) rows, plus the mean transfer late binding
    exposes (what early, jit and deadline save on an idle path of ``bw``)."""
    tot = {p: 0.0 for p in HOLD_POLICIES}
    exposed_late = 0.0
    for prompt, output in rows:
        output = max(output, 2)
        for p in HOLD_POLICIES:
            tot[p] += memory_time(perf, prompt, output, bw, p, **kw)
        exposed_late += perf.kv_bytes(prompt) / bw
    out = {f"{p}_vs_late": tot[p] / tot["late"] for p in HOLD_POLICIES if p != "late"}
    out["late_exposed_s"] = exposed_late / len(rows)
    return out


TRACES = {
    "Mooncake arxiv": "data/traces/mooncake_arxiv.jsonl",
    "Mooncake conversation": "data/traces/mooncake_conversation.jsonl",
    "Azure code 2023": "data/traces/azure_code_2023.csv",
    "Azure conversation 2023": "data/traces/azure_conv_2023.csv",
}


def _trace_rows(path: Path) -> list[tuple[int, int]]:
    from sim.workload import _load_azure, _load_mooncake
    rows = _load_mooncake(path) if path.suffix == ".jsonl" else _load_azure(path)
    return [(p, o) for _, p, o in rows]


def plot_memory_time(perf: PerfModel, path: Path, gbps: float = 100.0) -> None:
    """Early / late and deadline / late memory-time against prompt length,
    one line per output length (ordinal blue ramp, labelled at line ends)."""
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#14181d", "#4a525c", "#e8ebee"
    ramp = {16: "#84b9f3", 64: "#338ced", 256: "#1b64be", 1024: "#0e3d7e"}
    bw = gbps * 1e9 / 8
    prompts = [int(1000 * 2 ** (k / 4)) for k in range(0, 29)]  # 1k .. 128k
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, pol, title in [(axes[0], "early", "Early binding (no prefill queueing)"),
                           (axes[1], "deadline", "Deadline binding (margin 1.5)")]:
        ends = []
        for out, color in ramp.items():
            ys = [memory_time(perf, p, out, bw, pol) / memory_time(perf, p, out, bw, "late") for p in prompts]
            ax.plot(prompts, ys, color=color, lw=2, label=f"{out}")
            ends.append((ys[-1], out))
        # Line-end labels, nudged apart (log y) so close lines stay readable
        # and clear of the 1x reference line.
        prev = 1.0
        for y, out in sorted(ends):
            y_lab = max(y, prev * 1.14)
            prev = y_lab
            ax.annotate(f"{out}", (prompts[-1], y), xytext=(prompts[-1] * 1.12, y_lab),
                        va="center", fontsize=9, color=ink2)
        ax.axhline(1, color=ink2, lw=1, ls=(0, (4, 3)))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_yticks([1, 1.5, 2, 3, 5, 10], ["1×", "1.5×", "2×", "3×", "5×", "10×"])
        ax.minorticks_off()
        ax.set_xticks([1000, 4000, 16000, 64000], ["1k", "4k", "16k", "64k"])
        ax.set_xlim(900, 128000 * 2.0)
        ax.set_title(title, fontsize=11, color=ink, loc="left")
        ax.set_xlabel("Prompt tokens", color=ink2)
        ax.grid(color=grid, lw=0.8)
        ax.tick_params(colors=ink2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
    axes[0].set_ylabel("Decode memory-time ÷ late binding's", color=ink2)
    axes[0].legend(title="Output tokens", loc="upper left", frameon=False, fontsize=9, title_fontsize=9)
    fig.suptitle(f"Decode KV memory-time per request relative to late binding "
                 f"({gbps:.0f} Gb/s path, {DECODE_STEP_S * 1000:.0f} ms decode step)",
                 fontsize=12, color=ink, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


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

    plot_memory_time(perf, out / "memory_time.png")
    print("wrote", out / "memory_time.png")
    print("Decode memory-time relative to late binding (no queueing, idle path), and the mean")
    print("transfer late binding exposes. By Little's law, memory-time ratio = decode memory ratio.")
    for name, rel in TRACES.items():
        path = ROOT / rel
        if not path.exists():
            print(f"  {name}: {rel} missing, skipped")
            continue
        rows = _trace_rows(path)
        for g in (100, 25):
            t = trace_memory_table(perf, rows, g * 1e9 / 8)
            print(f"  {name:24s} {g:3d} Gb/s  early {t['early_vs_late']:5.2f}x  jit {t['jit_vs_late']:5.2f}x  "
                  f"deadline {t['deadline_vs_late']:5.2f}x  late exposes {t['late_exposed_s'] * 1000:5.0f} ms")


if __name__ == "__main__":
    main()

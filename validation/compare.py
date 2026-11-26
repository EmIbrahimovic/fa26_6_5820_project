"""Cross-check our simulator against SplitwiseSim and Frontier (plan §5.4).

  python -m validation.compare                 # everything
  python -m validation.compare --part pd       # A only
  python -m validation.compare --part compute  # B only

Part A, disaggregated serving: ours vs SplitwiseSim on identical requests.
  calib  one request at a time (no queueing), prompts 512..8192, 16 output tokens
  conv   Azure 2023 conversation trace, 3 arrival rates
  code   Azure 2023 code trace (prefill-heavy, short outputs), 3 arrival rates
  Setup: Llama-70B (320 KB KV/token) on H100, TP=4, 4 prefill + 4 decode
  instances, 400 Gb/s per KV transfer, prompts <= 8192 tokens.
  Pairs: our late binding <-> SplitwiseSim kv_jsq (KV sent after prefill);
         our early binding <-> SplitwiseSim overlap_kv_jsq (overlap modelled
         as 10x bandwidth). Both SplitwiseSim schedulers pick the decode
         instance on arrival by shortest queue.

Part B, compute model: ours vs SplitwiseSim vs Frontier (co-located; see
  validation/run_frontier.py for why Frontier cannot run disaggregated).
  prefill  TTFT of a lone request, prompts 512..8192
  decode   time per output token with B requests decoding together

Metrics, defined the same way for every simulator from per-request times:
  ttft  arrival -> first token
  post  end-to-end - ttft (KV transfer + waiting + all decode steps)
  e2e   arrival -> last token
Results go to validation/results/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

from sim import Simulation, load_config
from sim.config import ROOT
from sim.metrics import percentile
from sim.profiles import PerfModel
from sim.workload import Request, load_requests
from validation import run_frontier, run_splitwise

OUT = ROOT / "validation" / "results"
N_P, N_D = 4, 4
KV_GBPS = 400.0
MAX_PROMPT = 8192


# --------------------------------------------------------------------------
# workloads
# --------------------------------------------------------------------------
def calib_requests():
    return [(1.0 + 30.0 * i, p, 16) for i, p in enumerate([512, 1024, 2048, 4096, 8192])]


def trace_requests(path: str, n: int, rps: float):
    cfg = load_config(overrides={"workload": {"kind": "trace", "path": path, "max_requests": n,
                                              "max_prompt": MAX_PROMPT, "target_rps": rps}})
    return [(r.arrival, r.prompt_tokens, r.output_tokens) for r in load_requests(cfg, ROOT)]


def trace_stats(reqs):
    p = [r[1] for r in reqs]
    o = [r[2] for r in reqs]
    span = reqs[-1][0] - reqs[0][0]
    return {"n": len(reqs), "prompt_mean": statistics.fmean(p), "prompt_p50": percentile(p, 50),
            "output_mean": statistics.fmean(o), "output_p50": percentile(o, 50),
            "rate": (len(reqs) - 1) / span if span > 0 else math.nan}


# --------------------------------------------------------------------------
# simulators -> common rows {id, prompt, output, ttft, e2e}
# --------------------------------------------------------------------------
def ours_cfg(policy: str) -> dict:
    return load_config(overrides={
        "cluster": {"n_servers": (N_P + N_D) // 2, "instances_per_server": 2,
                    "servers_per_rack": (N_P + N_D) // 2, "pd_ratio": [N_P, N_D], "placement": "by_server"},
        "network": {"nic_gbps": KV_GBPS, "kv_nics_per_instance": 1, "nics_per_server": 8, "oversubscription": 1.0},
        "background": {"load": 0.0},
        "router": {"policy": policy, "staleness_s": 0.0},
    })


def run_ours(requests, policy: str):
    reqs = [Request(i, t, p, o) for i, (t, p, o) in enumerate(requests)]
    sim = Simulation(ours_cfg(policy), requests=reqs).run()
    return [{"id": r.id, "prompt": r.prompt_tokens, "output": r.output_tokens,
             "ttft": r.prefill_end - r.arrival, "e2e": r.completion - r.arrival} for r in sim.requests]


def run_sw(requests, name, scheduler, n_p=N_P, n_d=N_D):
    rows = run_splitwise.run(requests, name, n_prefill=n_p, n_decode=n_d, scheduler=scheduler, kv_gbps=KV_GBPS)
    return [{k: r[k] for k in ("id", "prompt", "output", "ttft", "e2e")} for r in rows]


PD_SIMS = [
    ("ours_late", lambda reqs, name: run_ours(reqs, "late")),
    ("splitwise_kv", lambda reqs, name: run_sw(reqs, name, "kv_jsq")),
    ("ours_early", lambda reqs, name: run_ours(reqs, "early")),
    ("splitwise_overlap", lambda reqs, name: run_sw(reqs, name + "_ov", "overlap_kv_jsq")),
]


def summarize(rows):
    out = {}
    for k in ("ttft", "post", "e2e"):
        xs = [r["e2e"] - r["ttft"] if k == "post" else r[k] for r in rows]
        out[f"{k}_mean"] = statistics.fmean(xs)
        out[f"{k}_p50"] = percentile(xs, 50)
        out[f"{k}_p99"] = percentile(xs, 99)
    out["n"] = len(rows)
    return out


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run_pd(exp: str, settings):
    summary = []
    for label, reqs in settings:
        for sim_name, fn in PD_SIMS:
            t0 = time.time()
            rows = fn(reqs, f"val_{exp}_{label}")
            s = summarize(rows)
            s.update({"exp": exp, "setting": label, "sim": sim_name, "wall_s": round(time.time() - t0, 1)})
            summary.append(s)
            write_csv(OUT / "requests" / f"{exp}_{label}_{sim_name}.csv", rows)
            print(f"[{exp} {label}] {sim_name:18s} ttft {s['ttft_mean']:.3f}/{s['ttft_p99']:.2f}  "
                  f"post {s['post_mean']:.3f}/{s['post_p99']:.2f}  e2e {s['e2e_mean']:.3f}/{s['e2e_p99']:.2f}",
                  flush=True)
    write_csv(OUT / f"pd_{exp}.csv", summary)


# --------------------------------------------------------------------------
# Part B: compute model
# --------------------------------------------------------------------------
PREFILL_PROMPTS = [512, 1024, 2048, 3072, 4096, 6144, 8192]
DECODE_BATCHES = [1, 4, 8, 16, 32, 64]
DECODE_PROMPT, DECODE_OUT = 512, 256


def compute_prefill():
    reqs = [(1.0 + 30.0 * i, p, 2) for i, p in enumerate(PREFILL_PROMPTS)]
    perf = PerfModel(load_config(), ROOT)
    sw = run_sw(reqs, "val_compute_prefill", "kv_jsq", 2, 2)
    fr = run_frontier.run(reqs, "val_compute_prefill")
    rows = []
    for i, p in enumerate(PREFILL_PROMPTS):
        rows.append({"prompt": p, "ours": perf.prefill_time(p), "splitwise": sw[i]["ttft"], "frontier": fr[i]["ttft"]})
        print(f"[prefill {p:>5}] ours {rows[-1]['ours']:.3f}  splitwise {rows[-1]['splitwise']:.3f}  "
              f"frontier {rows[-1]['frontier']:.3f}", flush=True)
    write_csv(OUT / "compute_prefill.csv", rows)


def per_token(rows):
    return statistics.fmean((r["e2e"] - r["ttft"]) / (r["output"] - 1) for r in rows)


def compute_decode():
    """B requests arrive together; time per output token after the first.
    Ours: the decode model itself (what every decode iteration in our
    simulator costs). SplitwiseSim: one decode instance (KV transfer of a
    512-token prompt is ~3 ms and is subtracted). Frontier: one co-located
    replica, so the first few steps also run the other requests' prefill
    chunks; 256 output tokens keep that share small."""
    perf = PerfModel(load_config(), ROOT)
    out = []
    for b in DECODE_BATCHES:
        # All B prompts must fit in one 4096-token prefill step: otherwise
        # Frontier mixes prefill chunks into decode batches, and Vidur's
        # profiles have no mixed-batch attention data.
        prompt = min(DECODE_PROMPT, 4096 // b)
        reqs = [(1.0, prompt, DECODE_OUT)] * b
        ctx = b * (prompt + DECODE_OUT / 2)  # average context over the run
        ours = perf.decode_iter_time(b, ctx)
        sw_rows = run_sw(reqs, f"val_compute_decode_{b}", "kv_jsq", 2, 2)
        # one prompt and one token instance per server pair; JSQ splits the
        # batch across the 2 token instances -> per-instance batch ~ b/2.
        fr_rows = run_frontier.run(reqs, f"val_compute_decode_{b}")
        xfer = perf.kv_bytes(prompt) / (KV_GBPS * 1e9 / 8)
        sw_tok = statistics.fmean((r["e2e"] - r["ttft"] - xfer) / (r["output"] - 1) for r in sw_rows)
        out.append({"batch": b, "prompt": prompt, "ours": ours, "splitwise": sw_tok, "frontier": per_token(fr_rows),
                    "splitwise_note": "batch split over 2 decode instances"})
        print(f"[decode B={b:>3}] ours {ours * 1000:.1f} ms  splitwise {sw_tok * 1000:.1f} ms  "
              f"frontier {out[-1]['frontier'] * 1000:.1f} ms", flush=True)
    write_csv(OUT / "compute_decode.csv", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="*", default=["pd", "compute"])
    ap.add_argument("--n", type=int, default=1000, help="requests per trace run")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    if "pd" in args.part:
        run_pd("calib", [("single", calib_requests())])
        conv = [(f"{r}rps", trace_requests("data/traces/azure_conv_2023.csv", args.n, r)) for r in (4, 8, 16)]
        code = [(f"{r}rps", trace_requests("data/traces/azure_code_2023.csv", args.n, r)) for r in (4, 8, 12)]
        meta["conv"] = {lab: trace_stats(q) for lab, q in conv}
        meta["code"] = {lab: trace_stats(q) for lab, q in code}
        (OUT / "workloads.json").write_text(json.dumps(meta, indent=2))
        run_pd("conv", conv)
        run_pd("code", code)
    if "compute" in args.part:
        compute_prefill()
        compute_decode()
    if "decode" in args.part:
        compute_decode()


if __name__ == "__main__":
    main()

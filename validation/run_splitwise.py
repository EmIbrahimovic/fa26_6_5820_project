"""Run SplitwiseSim (Patel et al.) on a list of requests and return per-request
TTFT, mean time between tokens, and end-to-end latency.

Configuration choices that make it comparable with our simulator (all are
added files in the SplitwiseSim checkout; none of its own files are edited):

* configs/config_local.yaml: the stock config without the Ray launcher block
  (Ray is only needed for multi-node sweeps).
* configs/model_repo/architectures/llama2-70b-gqa.yaml: SplitwiseSim sizes KV
  as 2 x tokens x hidden_size x layers x 2 bytes, which ignores grouped-query
  attention (8x too large for Llama-2-70B). hidden_size = 1024 (8 KV heads x
  128 dims) gives the true 320 KB/token. hidden_size is used for nothing else;
  timing is looked up by the architecture name, which stays "llama2-70b".
* configs/orchestrator_repo/schedulers/{kv_jsq,overlap_kv_jsq}_h100_400g.yaml:
  SplitwiseSim's KV-shipping join-shortest-queue schedulers with decode on
  H100 (stock configs decode on A100) and 400 Gb/s per transfer.
  The scheduler picks the prompt and token instance together on arrival.
  "kv_jsq" ships KV after prefill; "overlap_kv_jsq" models layer-wise overlap
  as 10x the bandwidth (SplitwiseSim's own approximation).

Cluster: DGX-H100 servers, TP=4 -> 2 instances per server. Prompt instances
on the first servers, token instances on the rest, prompt batches up to
`prefill_max_batch_tokens` tokens (matches our default 8192).
"""
from __future__ import annotations

import csv
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SW = ROOT / "external" / "splitwise-sim"
PY = SW / ".venv" / "bin" / "python"
GIB = 1024 ** 3


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def ensure_configs(kv_gbps: float) -> None:
    cfg = (SW / "configs" / "config.yaml").read_text().replace("\r", "")
    cfg = cfg.replace("  - override hydra/launcher: ray\n", "")
    cfg = cfg[: cfg.index("  launcher:")]
    _write(SW / "configs" / "config_local.yaml", cfg)
    _write(SW / "configs/model_repo/architectures/llama2-70b-gqa.yaml",
           "_target_: model.LLMArchitecture\nname: llama2-70b\nnum_layers: 80\n"
           "hidden_size: 1024  # 8 KV heads x 128 dims: true GQA KV size\nnum_heads: 32\n")
    bw_gib = kv_gbps * 1e9 / 8 / GIB  # SplitwiseSim multiplies by 1024**3
    for name, target in (("kv_jsq", "KVJSQScheduler"), ("overlap_kv_jsq", "OverlapKVJSQScheduler")):
        _write(SW / f"configs/orchestrator_repo/schedulers/{name}_h100_{int(kv_gbps)}g.yaml",
               f"_target_: scheduler.{target}\noverheads: {{}}\nexecutor_overheads:\n  submit_task: 0\n"
               f"  submit_flow: 0\n  finish_request: 0\nprompt_processors: [\"h100-80gb\"]\n"
               f"token_processors: [\"h100-80gb\"]\ntransfer_bandwidth: {bw_gib:.6f}\n")


def run(requests, name: str, *, n_prefill: int, n_decode: int, scheduler: str = "kv_jsq",
        kv_gbps: float = 400.0, prefill_max_batch_tokens: int = 8192, decode_max_batch: int = 256,
        seed: int = 0):
    """requests: iterable of (arrival_s, prompt_tokens, output_tokens).
    n_prefill / n_decode are instance counts (TP=4, two per server)."""
    if n_prefill % 2 or n_decode % 2:
        raise ValueError("instance counts must be even (2 TP=4 instances per DGX-H100)")
    ensure_configs(kv_gbps)
    trace = SW / "traces" / f"{name}.csv"
    with open(trace, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["request_id", "request_type", "application_id", "arrival_timestamp",
                    "batch_size", "prompt_size", "token_size"])
        for i, (t, p, o) in enumerate(requests):
            # +1 s: SplitwiseSim's instances finish spinning up just after t=0,
            # so a request at exactly t=0 finds none. Metrics are relative to
            # arrival, so the shift changes nothing else.
            w.writerow([i, 2, 0, f"{t + 1.0:.6f}", 1, int(p), int(o)])
    sched = f"{scheduler}_h100_{int(kv_gbps)}g"
    sp, sd = n_prefill // 2, n_decode // 2
    out_glob = f"results/{seed}/splitwise_{sp}_{sd}/{name}"
    shutil.rmtree(SW / out_glob, ignore_errors=True)
    args = [
        str(PY), "run.py", "--config-name", "config_local",
        "cluster=dgx-h100", "cluster.servers.0.count=0", f"cluster.servers.1.count={sp + sd}",
        "start_state=splitwise", "start_state.split_type=homogeneous",
        f"start_state.prompt.num_instances={sp}", f"start_state.token.num_instances={sd}",
        "start_state.prompt.tensor_parallelism=4", "start_state.token.tensor_parallelism=4",
        f"start_state.prompt.max_batch_tokens={prefill_max_batch_tokens}",
        f"start_state.token.max_batch_size={decode_max_batch}",
        "start_state.prompt.instance_names=[dgx-h100]", "start_state.token.instance_names=[dgx-h100]",
        "applications.0.model_architecture=llama2-70b-gqa", "applications.0.model_size=llama2-70b-fp16",
        f"applications.0.scheduler={sched}", "performance_model=db",
        f"trace.filename={name}", f"seed={seed}",
    ]
    res = subprocess.run(args, cwd=SW, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stdout[-3000:] + res.stderr[-3000:])
        raise RuntimeError("SplitwiseSim failed")
    detailed = list((SW / out_glob).glob("**/detailed/0.csv"))
    if len(detailed) != 1:
        raise RuntimeError(f"expected one detailed/0.csv under {out_glob}, found {detailed}")
    rows = []
    with open(detailed[0]) as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "id": int(float(r["request_ids"])),
                "prompt": int(float(r["prompt_sizes"])), "output": int(float(r["token_sizes"])),
                "ttft": float(r["ttft_times"]), "tbt": float(r["tbt_times"]),
                "e2e": float(r["response_times"]), "queue": float(r["queue_times"]),
            })
    rows.sort(key=lambda r: r["id"])
    return rows


if __name__ == "__main__":
    out = run([(1.0 + 30 * i, p, 16) for i, p in enumerate([512, 1024, 2048, 4096, 8192])],
              "val_probe", n_prefill=2, n_decode=2)
    for r in out:
        print(r)

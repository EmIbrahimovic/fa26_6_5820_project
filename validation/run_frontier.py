"""Run Frontier (Feng et al.) on a list of requests and return per-request
TTFT and end-to-end latency.

Why co-located mode only: every public Frontier version (main at db5a85b and
the pre-release-v0.2/0.3/0.4 branches) stubs out prefill-decode KV transfer.
`BaseClusterScheduler._should_trigger_kv_transfer` returns False, creating a
transfer raises "Disaggregated architecture support ... is not included in
this release", and the LOR/random cluster schedulers reject non-co-located
clusters. So Frontier cannot simulate disaggregated serving today. We use it
for what it can check independently: the compute model (prefill time vs.
prompt length, decode step time vs. batch size) for Llama-2-70B on H100 at
TP=4, built from Vidur's operator-level profiles rather than SplitwiseSim's
end-to-end measurements that our simulator uses.

Setup:
* Llama-2-70B, H100, TP=4, one replica (co-located), vLLM-v1 scheduler.
* Timing: random-forest predictors trained on Vidur's H100 profiles,
  converted by validation/frontier_convert_vidur.py.
* Chunked prefill with 4096-token chunks: Vidur's attention profile covers
  chunks <= 4096 with <= 4032 tokens of prior context, and random forests do
  not extrapolate, so prompts stay <= 8192 tokens.
* max_model_len raised to 16384 (Llama-2's own limit is 4096; the simulated
  cost model does not depend on it).
"""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FR = ROOT / "external" / "Frontier"
PY = FR / ".venv" / "bin" / "python"


def run(requests, name: str, *, n_replicas: int = 1, max_tokens_in_batch: int = 4096,
        max_model_len: int = 16384, max_num_seqs: int | None = None):
    """requests: iterable of (arrival_s, prompt_tokens, output_tokens)."""
    trace = FR / "outputs" / "validation_traces" / f"{name}.csv"
    trace.parent.mkdir(parents=True, exist_ok=True)
    with open(trace, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arrived_at", "num_prefill_tokens", "num_decode_tokens"])
        for t, p, o in requests:
            w.writerow([f"{t:.6f}", int(p), int(o)])
    out_dir = FR / "outputs" / "validation" / name
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    args = [str(PY), "-m", "frontier.main", "--simulation_mode", "online",
            "--sys_arch", "co-location", "--cluster_config_num_replicas", str(n_replicas),
            "--replica_config_attn_tensor_parallel_size", "4",
            "--replica_config_moe_tensor_parallel_size", "4",
            "--replica_config_device", "h100", "--replica_config_network_device", "h100_dgx",
            "--cc_backend_config_type", "analytical",
            "--replica_config_model_name", "meta-llama/Llama-2-70b-hf",
            "--replica_scheduler_config_type", "vllm_v1",
            "--vllm_v1_scheduler_config_enable_chunked_prefill",
            "--vllm_v1_scheduler_config_long_prefill_token_threshold", str(max_tokens_in_batch),
            "--vllm_v1_scheduler_config_max_tokens_in_batch", str(max_tokens_in_batch),
            "--vllm_v1_scheduler_config_max_model_len", str(max_model_len),
            "--request_generator_config_type", "trace_replay",
            "--trace_request_generator_config_trace_file", str(trace),
            "--trace_request_generator_config_max_tokens", str(max_model_len),
            "--metrics_config_output_dir", str(out_dir), "--metrics_config_run_id", name,
            "--metrics_config_write_metrics", "--metrics_config_store_request_metrics",
            "--no-metrics_config_store_plots", "--no-metrics_config_enable_chrome_trace",
            "--no-metrics_config_write_json_trace",
            "--no-random_forrest_execution_time_predictor_config_enable_dummy_mode"]
    if max_num_seqs:
        args += ["--vllm_v1_scheduler_config_batch_size_cap", str(max_num_seqs)]
    env = dict(os.environ, WANDB_DISABLED="true", VIDUR_DISABLE_WANDB="1", PYTHONPATH=str(FR))
    res = subprocess.run(args, cwd=FR, capture_output=True, text=True, env=env)
    (out_dir / "frontier.log").write_text(res.stdout + res.stderr)
    if res.returncode != 0:
        sys.stderr.write((res.stdout + res.stderr)[-4000:])
        raise RuntimeError("Frontier failed")
    files = list(out_dir.glob("**/request_metrics.csv"))
    if len(files) != 1:
        raise RuntimeError(f"expected one request_metrics.csv under {out_dir}, found {files}")
    with open(files[0]) as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        out.append({"id": int(float(r["Request Id"])),
                    "prompt": int(float(r["request_num_prefill_tokens"])),
                    "output": int(float(r["request_num_decode_tokens"])),
                    # Frontier reports milliseconds
                    "ttft": float(r["ttft"]) / 1000, "e2e": float(r["request_e2e_time"]) / 1000})
    out.sort(key=lambda x: x["id"])
    return out


if __name__ == "__main__":
    for r in run([(1.0 + 30 * i, p, 16) for i, p in enumerate([512, 1024, 2048, 4096, 8192])], "val_probe"):
        print(r)

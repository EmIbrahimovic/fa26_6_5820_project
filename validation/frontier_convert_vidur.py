"""Convert Vidur's Llama-2-70B / H100 profiling tables into Frontier's
legacy-compatible schema, so Frontier can simulate the same model and GPU as
our simulator and SplitwiseSim.

Why this is needed: Frontier ships only a Vidur-format ``mlp.csv`` for
Llama-2-70B on H100 and no attention table. Its predictor wants
``linear_op.csv`` and ``attention.csv`` with extra metadata columns. Frontier
is built on Vidur, and its own smoke-test datasets use exactly this
"legacy-compatible" schema (no ``typed_operator_contracts``), so we add the
metadata columns with the values those smoke datasets use and derive the
per-row sequence fields from Vidur's batch/chunk/context columns.

Inputs (in the Frontier checkout):
  data/profiling/compute/h100/meta-llama/Llama-2-70b-hf/mlp.csv           (shipped by Frontier, Vidur format)
  data/profiling/compute/h100/meta-llama/Llama-2-70b-hf/attention_vidur.csv (downloaded from microsoft/vidur)
Outputs (same directory): linear_op.csv, attention.csv

Known approximations, stated in the validation write-up:
  * Vidur has no separate ``attn_kv_cache_save`` timing; it is set to 0.
  * Vidur measured these tables in FP16; they are labelled BF16 (same width,
    the model's default precision in Frontier).
  * Vidur's attention covers prefill chunks <= 4096 tokens with <= 4032 tokens
    of prior context, and decode batches <= 128. Random forests do not
    extrapolate, so comparisons must stay inside that range.

Usage: python validation/frontier_convert_vidur.py external/Frontier
"""
import sys
from pathlib import Path

import pandas as pd


def main(frontier_root: str) -> None:
    d = Path(frontier_root) / "data/profiling/compute/h100/meta-llama/Llama-2-70b-hf"
    vidur_attn = d / "attention_vidur.csv"
    if not vidur_attn.exists():
        # first run: the downloaded file sits at attention.csv
        (d / "attention.csv").rename(vidur_attn)

    # ---- linear ops (from Vidur mlp.csv) ----------------------------------
    lin = pd.read_csv(d / "mlp.csv")
    for col in [c for c in lin.columns if c.startswith("time_stats.") and c.endswith(".mean")]:
        lin[col.replace(".mean", ".count")] = 1
    lin["use_qk_norm"] = False
    lin["attn_output_gate"] = False
    lin["padded_n_embd"] = lin["n_embd"]
    lin["padded_n_expanded_embd"] = lin["n_expanded_embd"]
    lin["model_arch"] = "generic"
    lin["is_step2_mini"] = False
    lin["share_expert_dim"] = float("nan")
    lin["share_q_dim"] = float("nan")
    lin["measurement_type"] = "CUDA_EVENT"
    lin["profiling_precision"] = "BF16"
    lin["quant_signature"] = "none"
    lin["model_architecture_profile"] = "generic"
    lin.to_csv(d / "linear_op.csv", index=False)

    # ---- attention (from Vidur attention.csv) -----------------------------
    a = pd.read_csv(vidur_attn)
    for stat in ("min", "max", "mean", "median", "std"):
        a[f"time_stats.attn_kv_cache_save.{stat}"] = 0.0
    for col in [c for c in a.columns if c.startswith("time_stats.") and c.endswith(".mean")]:
        a[col.replace(".mean", ".count")] = 1

    pre = a["is_prefill"].astype(bool)
    chunk = a["prefill_chunk_size"].astype(int)
    ctx = a["kv_cache_size"].astype(int)
    bs = a["batch_size"].astype(int)

    per_seq = chunk.where(pre, 1)  # prefill: one sequence of `chunk` tokens; decode: B sequences of 1
    a["is_mixed_batch"] = False
    a["mode"] = "even"
    a["seq_lens"] = [str([int(s)] * int(b)) for s, b in zip(per_seq, bs)]
    a["total_tokens"] = per_seq * bs
    for c in ("max_seq_len", "min_seq_len", "equal_seq_len"):
        a[c] = per_seq
    a["avg_seq_len"] = per_seq.astype(float)
    a["seq_len_variance"] = 0.0
    a["seq_len_std"] = 0.0
    a["seq_len_cv"] = 0.0
    a["is_chunked_prefill_sample"] = pre & (ctx > 0)
    a["chunk_start_token"] = ctx.where(pre, 0)
    a["chunk_end_token"] = (ctx + chunk).where(pre, 0)
    a["total_prefill_tokens"] = (ctx + chunk).where(pre, 0)
    a["profiling_precision"] = "BF16"
    a["model_arch"] = "generic"
    a["quant_signature"] = "none"
    a["measurement_type"] = "CUDA_EVENT"
    a["model_architecture_profile"] = "generic"
    a.to_csv(d / "attention.csv", index=False)
    print(f"wrote {d / 'linear_op.csv'} ({len(lin)} rows) and {d / 'attention.csv'} ({len(a)} rows)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "external/Frontier")

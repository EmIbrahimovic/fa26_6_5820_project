"""The agent's evaluation tool (Engram's ``run_simulation``).

    .venv/bin/python -m engram.run_simulation engram/workspace/new_algorithm.py

Checks the policy file, runs it on every dev scenario, and records the run as
the next ``experiments/exp_NNN/`` next to the policy file:

    exp_NNN/snapshot.py              the code that was run
    exp_NNN/score.txt                score and status
    exp_NNN/results/scenarios.csv    per-scenario metrics
    exp_NNN/results/requests/*.csv   per-request records, one file per scenario

Prints the per-scenario table and the score (lower is better; 1.0 = the
better of early/late binding in every scenario).
"""
from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from pathlib import Path

from engram import playground as pg


def best_so_far(exp_root: Path) -> tuple[float, str | None]:
    best, where = math.inf, None
    for f in sorted(exp_root.glob("exp_*/score.txt")):
        first = f.read_text().split()
        try:
            v = float(first[1]) if first and first[0] == "score:" else math.inf
        except (IndexError, ValueError):
            continue
        if v < best:
            best, where = v, f.parent.name
    return best, where


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file_path")
    ap.add_argument("--only", nargs="*", help="run just these scenarios (quick check; not scored as a full experiment)")
    args = ap.parse_args()

    path = Path(args.file_path).resolve()
    src = path.read_text()
    exp_root = path.parent / "experiments"
    prev_best, prev_where = best_so_far(exp_root)
    n = len(list(exp_root.glob("exp_*"))) + len(list(exp_root.glob("quick_*"))) + 1
    exp = exp_root / (f"exp_{n:03d}" if not args.only else f"quick_{n:03d}")
    exp.mkdir(parents=True, exist_ok=True)
    shutil.copy(path, exp / "snapshot.py")

    errs = pg.check_policy_source(src)
    if errs:
        msg = "status: REJECTED (policy reads state the router cannot see)\n" + "\n".join(errs)
        (exp / "score.txt").write_text("score: inf\n" + msg + "\n")
        print(msg)
        print(f"recorded {exp}")
        return 1

    ref = pg.refs("dev")
    t0 = time.time()
    if args.only:
        _, scen, _ = pg.load_suite("dev")
        bad = [s for s in args.only if s not in scen]
        if bad:
            print("unknown scenarios:", bad, "choose from", list(scen))
            return 1
    results = pg.run_suite(str(path), "dev", req_dir=exp / "results" / "requests", only=args.only)
    total, per = pg.score(results, ref)
    if args.only:
        total = float("nan")
    pg.results_csv(results, per, exp / "results" / "scenarios.csv")
    errors = {k: v["error"] for k, v in results.items() if "error" in v}
    status = "ERROR" if errors else ("PARTIAL" if args.only else "OK")
    lines = [f"score: {total:.6f}", f"status: {status}", f"wall_s: {time.time() - t0:.1f}"]
    lines += [f"{k}: {v:.6f}" for k, v in per.items()]
    lines += [f"error {k}: {v}" for k, v in errors.items()]
    (exp / "score.txt").write_text("\n".join(lines) + "\n")

    print(pg.table(results, per, ref))
    print()
    print(f"SCORE {total:.6f}   (lower is better; early={ref_score(ref, 'early'):.4f} "
          f"late={ref_score(ref, 'late'):.4f} threshold={ref_score(ref, 'threshold'):.4f})")
    if math.isfinite(prev_best):
        print(f"previous best in this workspace: {prev_best:.6f} ({prev_where}); "
              f"change {total - prev_best:+.6f}")
    print(f"recorded {exp}")
    return 0 if not errors else 2


def ref_score(ref: dict, policy: str) -> float:
    return pg.score(ref[policy], ref)[0]


if __name__ == "__main__":
    sys.exit(main())

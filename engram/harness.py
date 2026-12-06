"""Engram orchestrator: the agent handoff (Engram §3.2).

A run is a sequence of agents. Each starts with a fresh context, reads the
Research Digest and the Archive, works in engram/workspace/, and ends its
final message with "## Summary for Next Agent". The harness then archives
the workspace, appends the summary to the digest, and seeds the next
workspace with the agent's final code.

    python -m engram.harness refs                     # cache early/late/threshold baselines
    python -m engram.harness prepare                  # set up workspace + prompt for the next agent
    python -m engram.harness finalize --response F    # archive + digest after the agent finishes
    python -m engram.harness run --agents 5           # prepare -> `claude -p` -> finalize, in a loop
    python -m engram.harness test [FILE]              # held-out score (default: engram/best/policy.py)
    python -m engram.harness status

Agents can be driven by any runtime that can run shell commands and edit
files: `run` uses the Claude Code CLI headless; a Claude Code session can
instead spawn one fresh subagent per agent between `prepare` and `finalize`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from engram import playground as pg

E = pg.ENGRAM
REPO = pg.ROOT
WS = E / "workspace"
ARCHIVE = E / "Archive"
DIGEST = E / "research_digest.md"
BEST = E / "best"
LOG = E / "runs.csv"
PROTECTED = ["sim", "configs", "data/profiles", "engram/playground.py", "engram/run_simulation.py",
             "engram/harness.py", "engram/scenarios.yaml", "engram/scenarios_test.yaml",
             "engram/task.md", "engram/system_prompt.md", "engram/initial_program.py"]
SUMMARY_HEADING = "## Summary for Next Agent"


# --- helpers -----------------------------------------------------------------
def set_writable(path: Path, writable: bool) -> None:
    if not path.exists():
        return
    paths = [path] + (list(path.rglob("*")) if path.is_dir() else [])
    for p in paths:
        mode = p.stat().st_mode
        if writable:
            p.chmod(mode | stat.S_IWUSR)
        else:
            p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def done_agents() -> list[int]:
    return sorted(int(p.name.split("_")[1]) for p in ARCHIVE.glob("agent_*") if p.name.split("_")[1].isdigit())


def next_agent() -> int:
    d = done_agents()
    return (d[-1] + 1) if d else 1


def read_score(score_txt: Path) -> tuple[float, str]:
    vals = dict(l.split(": ", 1) for l in score_txt.read_text().splitlines() if ": " in l)
    try:
        return float(vals.get("score", "inf")), vals.get("status", "?")
    except ValueError:
        return math.inf, vals.get("status", "?")


def best_experiment(root: Path) -> tuple[float, Path | None, int]:
    """Best full (status OK) experiment under root; also the number of full runs."""
    best, where, n = math.inf, None, 0
    for f in sorted(root.glob("**/exp_*/score.txt")):
        s, status = read_score(f)
        if status != "OK":
            continue
        n += 1
        if s < best:
            best, where = s, f.parent
    return best, where, n


def protected_fingerprint() -> str:
    """Content hash of every protected file (works for untracked files too)."""
    import hashlib

    h = hashlib.sha256()
    for rel in PROTECTED:
        p = REPO / rel
        files = sorted(q for q in p.rglob("*") if q.is_file() and "__pycache__" not in q.parts) if p.is_dir() else [p]
        for q in files:
            h.update(str(q.relative_to(REPO)).encode())
            h.update(q.read_bytes() if q.exists() else b"<missing>")
    return h.hexdigest()


# --- commands ----------------------------------------------------------------
def cmd_refs(_args) -> None:
    for suite in ("dev", "test"):
        ref = pg.refs(suite)
        print(suite, {p: round(pg.score(ref[p], ref)[0], 4) for p in ("early", "late", "threshold")})


def render_prompt(n: int) -> str:
    sys_prompt = (E / "system_prompt.md").read_text()
    sys_prompt = sys_prompt.replace("{{AGENT_NUMBER}}", str(n)).replace("{{REPO}}", str(REPO))
    return (sys_prompt + "\n\n---\nBegin now with Phase A, Step 1. Your working directory is "
            f"{REPO}. When you are done, your final message must end with the "
            f"'{SUMMARY_HEADING}' section.\n")


def cmd_prepare(_args) -> None:
    n = next_agent()
    if not DIGEST.exists():
        DIGEST.write_text("# Research Digest\n\nTask: engram/task.md. One section per finished agent, "
                          "appended by the harness. Scores: lower is better; 1.0 = better of "
                          "early/late in every dev scenario.\n")
    if (WS / ".agent").exists():
        sys.exit(f"{WS} has experiments from an unfinished agent; finalize it first")
    WS.mkdir(parents=True, exist_ok=True)
    (WS / "experiments").mkdir(exist_ok=True)
    prev = ARCHIVE / f"agent_{n - 1}" / "new_algorithm.py"
    shutil.copyfile(prev if prev.exists() else E / "initial_program.py", WS / "new_algorithm.py")
    set_writable(DIGEST, False)
    set_writable(ARCHIVE, False)
    (WS / ".fingerprint").write_text(protected_fingerprint())
    (WS / ".agent").write_text(str(n))
    (WS / "prompt.md").write_text(render_prompt(n))
    print(f"prepared agent {n}; prompt: {WS / 'prompt.md'}")


def extract_summary(text: str) -> str | None:
    i = text.rfind(SUMMARY_HEADING)
    return text[i + len(SUMMARY_HEADING):].strip() if i >= 0 else None


def cmd_finalize(args) -> None:
    n = int((WS / ".agent").read_text())
    response = Path(args.response).read_text() if args.response else ""
    summary = extract_summary(response)
    best, where, n_runs = best_experiment(WS / "experiments")
    tampered = (WS / ".fingerprint").read_text() != protected_fingerprint()

    # Archive the workspace.
    dest = ARCHIVE / f"agent_{n}"
    ARCHIVE.mkdir(exist_ok=True)
    set_writable(ARCHIVE, True)
    if dest.exists():
        sys.exit(f"{dest} exists")
    shutil.move(str(WS), str(dest))
    (dest / "console.log").write_text(response)
    for f in (".fingerprint", ".agent"):
        (dest / f).unlink(missing_ok=True)

    # Harness-verified facts go first, then the agent's own summary.
    rel = where.relative_to(WS) if where else None
    lines = [f"\n## Agent {n} Summary", "",
             f"*Harness:* {n_runs} full runs; best verified score "
             f"{best:.6f} in `Archive/agent_{n}/{rel}`" if where else f"*Harness:* {n_runs} full runs; no valid score",
             ]
    if tampered:
        lines.append("*Harness:* WARNING: protected files changed during this agent's run; its results are suspect.")
    lines.append("")
    lines.append(summary if summary else "(The agent did not write a '## Summary for Next Agent' section.)")
    set_writable(DIGEST, True)
    with open(DIGEST, "a") as fh:
        fh.write("\n".join(lines) + "\n")

    # Global best.
    prev_best = float(json.loads((BEST / "meta.json").read_text())["dev_score"]) if (BEST / "meta.json").exists() else math.inf
    test_score = None
    if where and best < prev_best and not tampered:
        BEST.mkdir(exist_ok=True)
        shutil.copyfile(dest / rel / "snapshot.py", BEST / "policy.py")
        ref = pg.refs("test")
        test_score = pg.score(pg.run_suite(str(BEST / "policy.py"), "test"), ref)[0]
        (BEST / "meta.json").write_text(json.dumps({
            "agent": n, "experiment": f"Archive/agent_{n}/{rel}", "dev_score": best,
            "test_score": test_score, "time": datetime.now().isoformat(timespec="seconds")}, indent=1))
    new_log = not LOG.exists()
    with open(LOG, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_log:
            w.writerow(["agent", "finished", "full_runs", "best_dev_score", "best_exp", "new_global_best", "test_score", "summary_ok", "tampered"])
        w.writerow([n, datetime.now().isoformat(timespec="seconds"), n_runs, f"{best:.6f}", rel,
                    test_score is not None, f"{test_score:.6f}" if test_score is not None else "",
                    summary is not None, tampered])
    set_writable(DIGEST, False)
    set_writable(ARCHIVE, False)
    print(f"finalized agent {n}: best {best:.6f} ({rel}), {n_runs} runs"
          + (f"; new global best, held-out {test_score:.6f}" if test_score is not None else ""))


def cmd_run(args) -> None:
    """Fully automatic loop with the Claude Code CLI as the agent runtime."""
    for _ in range(args.agents):
        cmd_prepare(args)
        n = int((WS / ".agent").read_text())
        prompt = (WS / "prompt.md").read_text()
        cmd = ["claude", "-p", prompt, "--output-format", "json", "--permission-mode", "acceptEdits"]
        if args.model:
            cmd += ["--model", args.model]
        cmd += ["--allowedTools", "Bash,Read,Edit,Write,Grep,Glob"]
        if args.dry_run:
            print("would run:", " ".join(cmd[:2]), "<prompt.md>", " ".join(cmd[3:]))
            print("(dry run: workspace left prepared; run `finalize` or remove engram/workspace/.agent)")
            return
        print(f"agent {n}: running claude -p ...", flush=True)
        proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        try:
            text = json.loads(proc.stdout).get("result", "")
        except json.JSONDecodeError:
            text = proc.stdout + "\n" + proc.stderr
        resp = E / f".response_agent_{n}.md"
        resp.write_text(text)
        args.response = str(resp)
        cmd_finalize(args)
        resp.unlink()


def cmd_test(args) -> None:
    f = args.file or str(BEST / "policy.py")
    ref = pg.refs("test")
    res = pg.run_suite(f, "test")
    total, per = pg.score(res, ref)
    print(pg.table(res, per, ref))
    print(f"\nHELD-OUT SCORE {total:.6f}  (early={pg.score(ref['early'], ref)[0]:.4f} "
          f"late={pg.score(ref['late'], ref)[0]:.4f} threshold={pg.score(ref['threshold'], ref)[0]:.4f})")


def cmd_status(_args) -> None:
    if LOG.exists():
        print(LOG.read_text())
    if (BEST / "meta.json").exists():
        print("best:", (BEST / "meta.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("refs")
    sub.add_parser("prepare")
    f = sub.add_parser("finalize")
    f.add_argument("--response", help="file with the agent's final message")
    r = sub.add_parser("run")
    r.add_argument("--agents", type=int, default=1)
    r.add_argument("--model", default=None)
    r.add_argument("--dry-run", action="store_true")
    t = sub.add_parser("test")
    t.add_argument("file", nargs="?")
    sub.add_parser("status")
    args = ap.parse_args()
    {"refs": cmd_refs, "prepare": cmd_prepare, "finalize": cmd_finalize, "run": cmd_run,
     "test": cmd_test, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    main()

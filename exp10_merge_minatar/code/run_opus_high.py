"""A deviation from the frozen plan, written after the freeze (not in FROZEN.md): ask the fixed_size variant again
at reasoning effort `high` instead of `xhigh`, with at most 2 attempts instead of 6.

Why: both attempts at `xhigh` ended without an answer. In each, Claude Code hit the 128k output-token cap four
times in a row with thinking only and no text, about 85 minutes per attempt
(`../fixed_size/opus55/runs/merge_first_try/`, `../fixed_size/opus55/runs/merge_second_try/`; the second was stopped
by hand during its third call). `high` is the effort of Experiment 9. The prompt, the harness, the reader and the
scoring are the frozen ones (checked with freeze.py verify before sending).

CLAUDE_EXEC_MODEL_KEY=opus55 python3 run_opus_high.py
"""
import os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(EXP)
VARIANT, EFFORT, ATTEMPTS = "fixed_size", "high", 2


def main():
    if os.environ.get("CLAUDE_EXEC_MODEL_KEY") != "opus55":
        sys.exit("set CLAUDE_EXEC_MODEL_KEY=opus55")
    if subprocess.run([sys.executable, os.path.join(HERE, "freeze.py"), "verify"]).returncode != 0:
        sys.exit("frozen files changed: not running")
    runs = os.path.join(EXP, VARIANT, "opus55", "runs")
    out = os.path.join(runs, "merge")
    if os.path.exists(out):
        sys.exit(f"{out} exists: move the previous attempt away first")
    sys.path.insert(0, os.path.join(ROOT, "harness"))
    import claude_exec as ce
    import oneshot
    assert ce.KEY == "opus55" and ce.MODEL == "claude-opus-5-5"
    ce.MAX_ATTEMPTS = ATTEMPTS
    job = {"name": VARIANT, "prompt_file": os.path.join(EXP, VARIANT, "prompt.txt"), "out_dir": out}
    oneshot.run([job], EFFORT, os.path.join(runs, "loop.log"))
    shutil.copy(ce.INSTRUCTIONS_FILE, os.path.join(out, "instructions.md"))


if __name__ == "__main__":
    main()

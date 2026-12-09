"""Ask Claude Opus 5.5 once per width (width_80, width_96, width_112), all three at the same time: one fresh
conversation each, one reply, no tools, through the repository's harness (../../harness/claude_exec.py via
../../harness/oneshot.py's run(), unchanged), effort `high` (Experiment 9's), at most 2 attempts (a failed attempt,
i.e. no complete reply, is asked again once in a fresh conversation).

Refuses to run if the frozen files changed (freeze.py verify) or if a variant already has a run.
Start it detached so that it survives the end of the terminal session:
  CLAUDE_EXEC_MODEL_KEY=opus55 setsid nohup python3 run_opus.py > ../runs.log 2>&1 < /dev/null &
"""
import os, shutil, subprocess, sys, threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget


def main(variants):
    if os.environ.get("CLAUDE_EXEC_MODEL_KEY") != "opus55":
        sys.exit("set CLAUDE_EXEC_MODEL_KEY=opus55")
    if subprocess.run([sys.executable, os.path.join(HERE, "freeze.py"), "verify"]).returncode != 0:
        sys.exit("frozen files changed: not running")
    for v in variants:
        if os.path.exists(os.path.join(budget.EXP, v, "opus55")):
            sys.exit(f"{v} already has a run: not running again")
    sys.path.insert(0, os.path.join(budget.ROOT, "harness"))
    import claude_exec as ce
    import oneshot
    assert ce.KEY == "opus55" and ce.MODEL == "claude-opus-5-5"
    ce.MAX_ATTEMPTS = budget.MAX_ATTEMPTS

    def one(v):
        runs = os.path.join(budget.EXP, v, "opus55", "runs")
        job = {"name": v, "prompt_file": os.path.join(budget.EXP, v, "prompt.txt"), "out_dir": os.path.join(runs, "merge")}
        oneshot.run([job], budget.EFFORT, os.path.join(runs, "loop.log"))
        shutil.copy(ce.INSTRUCTIONS_FILE, os.path.join(runs, "merge", "instructions.md"))

    threads = [threading.Thread(target=one, args=(v,)) for v in variants]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main(sys.argv[1:] or budget.VARIANTS)

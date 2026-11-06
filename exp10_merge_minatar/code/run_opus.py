"""Ask Claude Opus 5.5 once per variant (fixed_size, free_shape): one fresh conversation, one reply, no tools, through
the repository's harness (../../harness/claude_exec.py via ../../harness/oneshot.py's run(), unchanged), with the
reasoning effort of the experiment this one builds on.

Refuses to run if the frozen files changed (freeze.py verify) or if a variant already has a run (exactly one model run
per variant; the harness's own retries after a failed attempt are kept in the same folder as fail<k>_*).

CLAUDE_EXEC_MODEL_KEY=opus55 python3 run_opus.py [variant ...]
"""
import os, shutil, subprocess, sys, threading

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(EXP)
EFFORT = {"exp9_merge_diffusion": "high", "exp10_merge_minatar": "xhigh"}[os.path.basename(EXP)]
VARIANTS = ("fixed_size", "free_shape")


def main(variants):
    if os.environ.get("CLAUDE_EXEC_MODEL_KEY") != "opus55":
        sys.exit("set CLAUDE_EXEC_MODEL_KEY=opus55")
    if subprocess.run([sys.executable, os.path.join(HERE, "freeze.py"), "verify"]).returncode != 0:
        sys.exit("frozen files changed: not running")
    for v in variants:
        d = os.path.join(EXP, v, "opus55", "runs", "merge")
        if os.path.exists(os.path.join(d, "events.jsonl")) or os.path.exists(os.path.join(d, "run.json")):
            sys.exit(f"{v} already has a run: not running again")
    sys.path.insert(0, os.path.join(ROOT, "harness"))
    import claude_exec as ce
    import oneshot
    assert ce.KEY == "opus55" and ce.MODEL == "claude-opus-5-5"

    def one(v):
        runs = os.path.join(EXP, v, "opus55", "runs")
        job = {"name": v, "prompt_file": os.path.join(EXP, v, "prompt.txt"), "out_dir": os.path.join(runs, "merge")}
        oneshot.run([job], EFFORT, os.path.join(runs, "loop.log"))
        shutil.copy(ce.INSTRUCTIONS_FILE, os.path.join(runs, "merge", "instructions.md"))

    threads = [threading.Thread(target=one, args=(v,)) for v in variants]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main(sys.argv[1:] or VARIANTS)

"""Single-reply experiments (1, 2, 4, 5): one fresh conversation per prompt, one reply, no feedback.

Each job sends the exact prompt Astra got (read from Astra's run folder, byte for byte) to the model chosen by
CLAUDE_EXEC_MODEL_KEY (see claude_exec.py) with the same reasoning effort, and writes the turn's files into the
job's folder.
"""
import hashlib, json, os, shutil, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import claude_exec as ce


def run(jobs, effort, log_path, workers=1, instructions_to=None):
    """jobs: list of {"name", "prompt_file", "out_dir"}. Returns {name: (run record, answer)}."""
    log = ce.logger(log_path)
    for d in {os.path.dirname(log_path)} | ({instructions_to} if instructions_to else set()):
        os.makedirs(d, exist_ok=True)
    if instructions_to:
        shutil.copy(ce.INSTRUCTIONS_FILE, os.path.join(instructions_to, "instructions.md"))

    def one(job):
        prompt = open(job["prompt_file"]).read()
        log(f"{job['name']}: asking ({len(prompt):,} chars, sha256 {hashlib.sha256(prompt.encode()).hexdigest()[:12]})")
        rec, answer = ce.turn(prompt, job["out_dir"], effort, log=lambda m: log(f"{job['name']}: {m}"))
        u = rec["audit"]["usage"] or {}
        log(f"{job['name']}: done, ok {rec['ok']}, tool-free {rec['audit']['tool_free']}, "
            f"{rec['wall_s']} s, output {u.get('output_tokens')} tokens "
            f"(thinking {(u.get('output_tokens_details') or {}).get('thinking_tokens')}), "
            f"stop {rec['audit']['stop_reason']}, single call {rec['audit']['single_call']}")
        return job["name"], (rec, answer)

    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, jobs))


if __name__ == "__main__":
    # python harness/oneshot.py <experiment>   (exp1 | exp2 | exp4 | exp5)
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exp = sys.argv[1]
    if exp == "exp1":     # Experiment 1: four networks, effort high, two workers (as the Codex harness)
        base = os.path.join(ROOT, "exp1_which_game")
        jobs = [{"name": g, "prompt_file": f"{base}/runs/{g}/prompt.txt", "out_dir": f"{base}/{ce.KEY}/runs/{g}"}
                for g in ("breakout", "pong", "pacman", "freeway")]
        res = run(jobs, "high", f"{base}/{ce.KEY}/runs/loop.log", workers=2)
        for g in res:
            shutil.copy(ce.INSTRUCTIONS_FILE, f"{base}/{ce.KEY}/runs/{g}/instructions.md")
    elif exp == "exp2":   # Experiment 2: three diffusion models, effort high, one after another
        base = os.path.join(ROOT, "exp2_diffusion")
        jobs = [{"name": s, "prompt_file": f"{base}/runs/{s}/prompt.txt", "out_dir": f"{base}/{ce.KEY}/runs/{s}"}
                for s in ("circle", "square", "triangle")]
        res = run(jobs, "high", f"{base}/{ce.KEY}/runs/loop.log", workers=1)
        for s in res:
            shutil.copy(ce.INSTRUCTIONS_FILE, f"{base}/{ce.KEY}/runs/{s}/instructions.md")
    elif exp == "exp4":   # Experiment 4: the one-shot repair, effort high
        base = os.path.join(ROOT, "exp4_fix_car")
        out = f"{base}/{ce.KEY}/runs/oneshot_repair"
        jobs = [{"name": "one-shot", "prompt_file": f"{base}/runs/oneshot_repair/reply/prompt.txt",
                 "out_dir": f"{out}/reply"}]
        run(jobs, "high", f"{out}/loop.log", instructions_to=out)
        shutil.copy(f"{out}/reply/prompt.txt", f"{out}/reply/message.txt")
    elif exp == "exp5":   # Experiment 5: three MinAtar games, effort xhigh, one fresh conversation each
        base = os.path.join(ROOT, "exp5_write_from_scratch")
        jobs = [{"name": g, "prompt_file": f"{base}/runs/{g}/message.txt",
                 "out_dir": f"{base}/{ce.KEY}/runs/{g}/reply"} for g in ("breakout", "seaquest", "asterix")]
        res = run(jobs, "xhigh", f"{base}/{ce.KEY}/runs/loop.log", workers=3)
        for g in res:
            shutil.copy(f"{base}/runs/{g}/message.txt", f"{base}/{ce.KEY}/runs/{g}/message.txt")
            shutil.copy(ce.INSTRUCTIONS_FILE, f"{base}/{ce.KEY}/runs/{g}/instructions.md")
    else:
        sys.exit("unknown experiment " + exp)

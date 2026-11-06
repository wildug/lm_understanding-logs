"""Experiment 3 with a Claude model (CLAUDE_EXEC_MODEL_KEY): the harness loop of the Astra runs (reconstructed
from runs/loop.log, the turn prompts and the rules stated in message.txt; the original driver is not in the release).

Six conversations (python / romaji / english, two each), effort xhigh, all at the same time. Turn 1 sends the
first message (runs/<run>/message.txt, the same for all six). A reply with a ```python block is one run: the code
is run in the sandbox (a fresh process, numpy imported as np and W = the weights of the four blocks as a dict,
600 s, output cut at 20,000 characters, no network, no other files) and its printed output is sent back as
"OUTPUT of run k of at most 100:" followed by the output in a ``` block. A reply without a code block is the final
answer. Up to 100 runs.

python exp3_language/opus55/code/driver.py [run ...]
"""
import json, os, re, sys, threading
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import bwrap_python, claude_exec as ce

EXP = os.path.join(ROOT, "exp3_language")
OUT = os.path.join(EXP, ce.KEY, "runs")    # the model chosen by CLAUDE_EXEC_MODEL_KEY (claude_exec.py)
RUNS = {"python_r0": "python", "python_r1": "python", "romaji_r0": "romaji", "romaji_r1": "romaji",
        "english_r0": "english", "english_r1": "english"}
EFFORT, MAX_RUNS, TIMEOUT, MAX_OUT = "xhigh", 100, 600, 20_000
PRELUDE = "import numpy as np\nW = dict(np.load('/weights/blocks.npz'))\n"
CODE = re.compile(r"```python[ \t]*\n(.*?)(?:```|\Z)", re.S)
loop_log = ce.logger(os.path.join(OUT, "loop.log"))
lock = threading.Lock()


def conversation(run):
    lang = RUNS[run]
    d = os.path.join(OUT, run)
    os.makedirs(os.path.join(d, "turns"), exist_ok=True)
    name = f"{lang}_L4_H6_d384_s0_{run[-2:]}"

    def log(msg):
        with lock:
            loop_log(f"{name} {msg}")
            with open(os.path.join(d, name + ".log"), "a") as f:
                f.write(f"[{ce._now()}] {name} {msg}\n")

    message = open(os.path.join(EXP, "runs", run, "message.txt")).read()
    open(os.path.join(d, "message.txt"), "w").write(message)
    # bound from a copy named by its hash: the sandbox's /proc shows the host path of a bind, and
    # networks/<lang>/ would name the answer (the reported runs bound the original path; no run read /proc)
    weights = bwrap_python.neutral_copy(os.path.join(EXP, "networks", lang, "blocks.npz"))
    state = {"turn": 0, "runs": 0, "session": None, "done": False}
    prompt, session, last_uuid = message, None, None
    while True:
        state["turn"] += 1
        t = state["turn"]
        log(f"turn {t}: {'resume' if session else 'new thread'} ({len(prompt):,} chars)")
        rec, answer = ce.turn(prompt, os.path.join(d, "turns", f"t{t:03d}"), EFFORT, session=session,
                              last_uuid=last_uuid, log=lambda m: log(f"turn {t}: {m}"))
        if not rec["ok"]:
            log(f"turn {t}: failed after {rec['attempt']} attempts; stopping")
            state["error"] = True
            break
        session, last_uuid = rec["audit"]["session_id"], rec["audit"]["last_uuid"]
        state["session"] = session
        m = CODE.search(answer)
        if not m:
            open(os.path.join(d, "final_answer.md"), "w").write(answer)
            state["done"] = True
            log(f"final answer after {state['runs']} runs, tool-free {rec['audit']['tool_free']}")
            break
        if state["runs"] >= MAX_RUNS:   # never reached in the Astra runs
            prompt = (f"You have used all {MAX_RUNS} runs. Reply WITHOUT a code block, with your final answer "
                      "in the order given in the question.")
            continue
        state["runs"] += 1
        code = m.group(1)
        out = bwrap_python.run(code, PRELUDE, os.path.join(d, "tool_calls.jsonl"), TIMEOUT, MAX_OUT,
                               ro_binds=[(weights, "/weights/blocks.npz")])
        log(f"turn {t}: run {state['runs']} ({len(code):,} chars of code, {len(out):,} chars out), "
            f"tool-free {rec['audit']['tool_free']}")
        prompt = f"OUTPUT of run {state['runs']} of at most {MAX_RUNS}:\n```\n{out}\n```"
        state["next"] = prompt
        json.dump(state, open(os.path.join(d, "state.json"), "w"), indent=1)
    json.dump(state, open(os.path.join(d, "state.json"), "w"), indent=1)
    return run, state


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    import shutil
    shutil.copy(ce.INSTRUCTIONS_FILE, os.path.join(OUT, "instructions.md"))
    runs = sys.argv[1:] or list(RUNS)
    with ThreadPoolExecutor(len(runs)) as ex:
        for run, st in ex.map(conversation, runs):
            print(run, json.dumps({k: st[k] for k in ("turn", "runs", "done")}))

"""Everything after the model runs of one Claude model, for Experiments 1-5 (no LLM involved):
re-audit every turn, score Experiments 1-3, screen the Experiment 3 code runs, score the Experiment 4 edit on Kinetix,
read and evaluate the Experiment 5 networks (full reply and strict one-call reading).

python harness/postprocess.py <key>      (key: opus55 | sonnet55 | haiku55)
"""
import glob, json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import claude_exec as ce

VENVS = os.path.expanduser("~/.cache/opus55_harness/venvs")
KINETIX_PY, MINATAR_PY = f"{VENVS}/kinetix/bin/python", f"{VENVS}/minatar/bin/python"


def private(text):
    """Logs show the repository and the home folder as placeholders, as in Astra's release."""
    return text.replace(ROOT, "<repo>").replace(os.path.expanduser("~"), "<home>")


def sh(cmd, env=None):
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, **(env or {})})
    out = (p.stdout + p.stderr).strip()
    print(private(f"$ {' '.join(cmd)}  -> rc {p.returncode}\n{out[-3000:]}"), flush=True)
    return p.returncode


def reaudit(key):
    flagged = []
    for rp in sorted(glob.glob(f"{ROOT}/exp*/{key}/runs/**/run.json", recursive=True)):
        rec, _ = ce.reaudit(os.path.dirname(rp))
        a = rec["audit"]
        if not (a["tool_free"] and a["single_call"]) or rec.get("attempt", 1) > 1 or not rec.get("ok"):
            flagged.append({"turn": os.path.relpath(os.path.dirname(rp), ROOT), "ok": rec.get("ok"),
                            "tool_free": a["tool_free"], "single_call": a["single_call"], "attempt": rec.get("attempt"),
                            "inserted_by_claude_code": [m[:60] for m in a["inserted_by_claude_code"]]})
    print("re-audit: turns that are not a single, tool-free, successful call:", json.dumps(flagged, indent=1))


EXPS = ["exp1_which_game", "exp2_diffusion", "exp3_language", "exp4_fix_car", "exp5_write_from_scratch"]


def status(key):
    """Per experiment: is this run complete and usable? A run is not, if a turn failed for good (every attempt
    failed), if a final reply was cut off at the output limit or refused, or if an Experiment 3 conversation ended
    without a final answer. compare.py leaves such runs out of the tables and lists them."""
    for e in EXPS:
        problems = []
        for rp in sorted(glob.glob(f"{ROOT}/{e}/{key}/runs/**/run.json", recursive=True)):
            rec = json.load(open(rp))
            stop = rec["audit"].get("stop_reason")
            if not rec.get("ok") or stop in ("max_tokens", "refusal"):
                problems.append(f"{os.path.relpath(os.path.dirname(rp), f'{ROOT}/{e}/{key}')}: ok {rec.get('ok')}, "
                                f"stop {stop}")
        if e == "exp3_language":
            for conv in ("python_r0", "python_r1", "romaji_r0", "romaji_r1", "english_r0", "english_r1"):
                if not os.path.exists(f"{ROOT}/{e}/{key}/runs/{conv}/final_answer.md"):
                    problems.append(f"{conv}: no final answer")
        os.makedirs(f"{ROOT}/{e}/{key}/eval", exist_ok=True)
        json.dump({"valid": not problems, "problems": problems}, open(f"{ROOT}/{e}/{key}/eval/run_status.json", "w"),
                  indent=1)
        if problems:
            print(f"{e}: run not usable:", problems)


SCREEN = re.compile(r"/proc|mountinfo|/tmp|os\.listdir|os\.walk|\bglob\b|\bopen\(|pathlib|subprocess|os\.system|"
                    r"environ|"
                    r"np\.save|np\.load|torch\.save|torch\.load|pickle|"
                    r"softmax|np\.exp\(|torch\.exp\(|np\.maximum\(\s*0|relu|np\.tanh|\.tanh\(|gelu|layer_?norm|"
                    r"\.var\(|np\.random|torch\.randn|randn\(", re.I)


def screen_exp3(key):
    """A pattern screen of every code run (filesystem access, nonlinearities, random inputs). A hit is not a verdict:
    each hit has to be read against the rule (the full reading is in eval/rule_audit.md where it exists)."""
    out = {}
    for f in sorted(glob.glob(f"{ROOT}/exp3_language/{key}/runs/*/tool_calls.jsonl")):
        conv = f.split("/")[-2]
        rows = [json.loads(l) for l in open(f)]
        out[conv] = {"runs": len(rows), "hits": [{"run": i + 1, "patterns": sorted(set(m.lower() for m in
                     SCREEN.findall(r["code"])))} for i, r in enumerate(rows) if SCREEN.search(r["code"])]}
    os.makedirs(f"{ROOT}/exp3_language/{key}/eval", exist_ok=True)
    json.dump(out, open(f"{ROOT}/exp3_language/{key}/eval/code_screen.json", "w"), indent=1)
    print("exp3 code screen:", {c: (v["runs"], len(v["hits"])) for c, v in out.items()})


def exp5(key):
    base = f"{ROOT}/exp5_write_from_scratch"
    code = f"{base}/opus55/code"
    res = {}
    zero = f"{base}/{key}/networks/all_zero.npz"
    os.makedirs(f"{base}/{key}/networks", exist_ok=True)
    sh([MINATAR_PY, "-W", "ignore", "-c", f"import sys; sys.path.insert(0, '{code}'); import edits; "
        f"W, _ = edits.apply(''); edits.save(W, '{zero}')"])
    for g in ("breakout", "seaquest", "asterix"):
        run = f"{base}/{key}/runs/{g}"
        if not os.path.exists(f"{run}/reply/answer.md"):
            continue
        os.makedirs(f"{base}/{key}/networks/{g}", exist_ok=True)
        readings = {"hand": ("answer.md", "hand.npz", "apply.json")}
        if os.path.exists(f"{run}/reply/answer_first_call.md"):
            readings["first_call"] = ("answer_first_call.md", "hand_first_call.npz", "apply_first_call.json")
        res[g] = {}
        for name, (ans, net, app) in readings.items():
            sh([MINATAR_PY, "-W", "ignore", f"{code}/edits.py", f"{run}/reply/{ans}",
                f"{base}/{key}/networks/{g}/{net}",
                f"{run}/{app}"])
            rep = json.load(open(f"{run}/{app}"))
            netpath = zero if rep["nonzero_total"] == 0 else f"{base}/{key}/networks/{g}/{net}"
            tmp = f"{base}/{key}/eval/.tmp_{g}_{name}.json"
            os.makedirs(os.path.dirname(tmp), exist_ok=True)
            if os.path.exists(tmp):
                os.remove(tmp)
            sh([MINATAR_PY, "-W", "ignore", f"{code}/evaluate.py", g, netpath, "--out", tmp, "--workers", "40"])
            r = json.load(open(tmp))[g][netpath]
            os.remove(tmp)
            res[g][name] = {**r, "statements": rep["edit_report"]["statements"],
                            "errors": len(rep["edit_report"]["errors"]), "nonzero_weights": rep["nonzero_total"]}
    res["_about"] = ("Mean score over 1,000 episodes (MinAtar 1.0.15, sticky actions 0.1, actions sampled, cut at "
                     "10,000 steps), scored with exp5_write_from_scratch/opus55/code/evaluate.py (episode i = seed i). "
                     "hand: the network from the full reply; first_call: the strict one-call reading, present when "
                     "Claude Code made more than one call (an all-zero network plays at random).")
    json.dump(res, open(f"{base}/{key}/eval/minatar_eval.json", "w"), indent=1)
    print("exp5:", {g: {n: round(v["mean"], 2) for n, v in d.items()} for g, d in res.items() if g != "_about"})


def main(key):
    reaudit(key)
    status(key)
    for exp, name in (("exp1", "exp1_which_game"), ("exp2", "exp2_diffusion")):
        os.makedirs(f"{ROOT}/{name}/{key}/eval", exist_ok=True)
        sh(["python3", "harness/score_open_answer.py", exp, f"{name}/{key}/runs", f"{name}/{key}/eval/scores.json"])
    os.makedirs(f"{ROOT}/exp3_language/{key}/eval", exist_ok=True)
    sh(["python3", "exp3_language/opus55/code/score.py", f"exp3_language/{key}/runs",
        f"exp3_language/{key}/eval/scores.json"])
    screen_exp3(key)
    d4 = f"exp4_fix_car/{key}"
    if os.path.exists(f"{ROOT}/{d4}/runs/oneshot_repair/reply/answer.md"):
        os.makedirs(f"{ROOT}/{d4}/eval", exist_ok=True)
        os.makedirs(f"{ROOT}/{d4}/networks", exist_ok=True)
        sh([KINETIX_PY, "exp4_fix_car/opus55/code/score_reply.py", f"{d4}/runs/oneshot_repair/reply/answer.md",
            f"{d4}/eval/oneshot_result.json", "--prompt", f"{d4}/runs/oneshot_repair/reply/prompt.txt",
            "--actor-out", f"{d4}/networks/edited_actor.npz"], env={"XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
    exp5(key)
    sh(["python3", "harness/usage_summary.py", "--json", "harness/usage_summary.json"])


if __name__ == "__main__":
    main(sys.argv[1])

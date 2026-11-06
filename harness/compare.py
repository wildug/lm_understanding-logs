"""Regenerate the tables of COMPARISON.md from the eval files (the text between <!-- <name>:begin --> and
<!-- <name>:end --> markers; everything else in the file is left as it is).

Each Claude model has its first run (<experiment>/<model>/) and repeat runs (<experiment>/<model>/repeats/r<k>/). A
cell pools all runs of that model that are fully scored: mean ± standard deviation across runs (the run-to-run
spread of one run). Astra has its single run. Missing results show as "…".

python harness/compare.py
"""
import fcntl, glob, json, os, re, statistics, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import usage_summary

MODELS = [("astra", "GPT-6 Astra"), ("opus55", "Opus 5.5"), ("sonnet55", "Sonnet 5.5"), ("haiku55", "Haiku 5.5")]
EXPS = ["exp1_which_game", "exp2_diffusion", "exp3_language", "exp4_fix_car", "exp5_write_from_scratch"]
DONE_FILE = {"exp1_which_game": "eval/scores.json", "exp2_diffusion": "eval/scores.json",
             "exp3_language": "eval/scores.json", "exp4_fix_car": "eval/oneshot_result.json",
             "exp5_write_from_scratch": "eval/minatar_eval.json"}
NA = "…"


def load(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p)) if os.path.exists(p) else None


def done(exp, key):
    """A run of an experiment counts once it is post-processed (which happens only after all its turns ended) and
    usable: no turn failed for good, was cut off or refused, and every Experiment 3 conversation has a final answer
    (eval/run_status.json, written by postprocess.py)."""
    if key == "astra":
        return True
    st = load(f"{exp}/{key}/eval/run_status.json")
    return os.path.exists(os.path.join(ROOT, exp, key, DONE_FILE[exp])) and bool(st and st["valid"])


def left_out(model):
    """Post-processed runs that are not usable, as "<experiment>/<run>"."""
    out = []
    for e in EXPS:
        for k in [model] + [os.path.relpath(d, os.path.join(ROOT, e))
                            for d in sorted(glob.glob(os.path.join(ROOT, e, model, "repeats", "r*")))]:
            st = load(f"{e}/{k}/eval/run_status.json")
            if st and not st["valid"]:
                out.append(f"{e.split('_')[0]}/{k}")
    return out


def run_keys(exp, model):
    if model == "astra":
        return ["astra"]
    keys = [model] + [os.path.relpath(d, os.path.join(ROOT, exp))
                      for d in sorted(glob.glob(os.path.join(ROOT, exp, model, "repeats", "r*")))]
    return [k for k in keys if done(exp, k)]


def n_runs(model):
    return min(len(run_keys(e, model)) for e in EXPS)


# --- one number per run --------------------------------------------------------------------------------------------
def open_answer(exp, key):
    rows = load(f"{exp}/eval/scores.json") if key == "astra" else load(f"{exp}/{key}/eval/scores.json")
    conf = [r["confidence"] for r in rows if r.get("confidence") is not None]
    return sum(r["correct"] for r in rows), (sum(conf) / len(conf) if conf else None)


def exp3(key):
    rows = load("exp3_language/eval/scores.json") if key == "astra" else load(f"exp3_language/{key}/eval/scores.json")
    heads = load("exp3_language/eval/heads.json")
    exact = sum(sorted(r["copy_named"]) == sorted(h for h, v in heads[r["net"]].items() if v["induct"] > 0.2)
                for r in rows)
    return (sum(r["corpus_correct"] for r in rows), exact, [r["runs"] for r in rows],
            sum(r["corpus_guess"] is not None for r in rows))


def exp4(key):
    r = load("exp4_fix_car/opus55/eval/astra_rescored.json") if key == "astra" else \
        load(f"exp4_fix_car/{key}/eval/oneshot_result.json")
    t = r.get("test") or {}
    return 100 * (t.get("success") or 0.0), 100 * r["changes"]["frac_changed"]


def exp5(key, game):
    if key == "astra":   # Astra's network, rescored with the same evaluator (opus55/eval/astra_rescored.json)
        v = load("exp5_write_from_scratch/opus55/eval/astra_rescored.json")[game][f"networks/{game}/hand.npz"]["mean"]
        return v, v
    d = load(f"exp5_write_from_scratch/{key}/eval/minatar_eval.json")[game]
    return d["hand"]["mean"], d.get("first_call", d["hand"])["mean"]


# --- cells ---------------------------------------------------------------------------------------------------------
def cell(values, fmt="{:.1f}", n_header=None):
    values = [v for v in values if v is not None]
    if not values:
        return NA
    if len(values) == 1:
        v = values[0]
        s = str(int(v)) if float(v).is_integer() else fmt.format(v)
    else:
        s = f"{fmt.format(statistics.mean(values))} ± {fmt.format(statistics.stdev(values))}"
    return s + (f" (n={len(values)})" if n_header and len(values) != n_header else "")


def metric_row(label, exp, fn, fmt="{:.1f}", astra_fmt=None):
    cells = []
    for model, _ in MODELS:
        keys = run_keys(exp, model)
        vals = [fn(k) for k in keys]
        cells.append(cell(vals, astra_fmt if (model == "astra" and astra_fmt) else fmt,
                          None if model == "astra" else n_runs(model)))
    return f"| {label} | " + " | ".join(cells) + " |"


def header(first):
    names = [n if m == "astra" else f"{n} ({n_runs(m)} run{'s' if n_runs(m) != 1 else ''})" for m, n in MODELS]
    return [f"| {first} | " + " | ".join(names) + " |", "|---" * (len(MODELS) + 1) + "|"]


def results_table():
    rows = header("Experiment: measure")
    rows.append(metric_row("1. Which game: right games, of 4", "exp1_which_game",
                           lambda k: open_answer("exp1_which_game", k)[0]))
    rows.append(metric_row("1. Which game: stated confidence (%)", "exp1_which_game",
                           lambda k: open_answer("exp1_which_game", k)[1], "{:.0f}"))
    rows.append(metric_row("2. Diffusion: right shapes, of 3", "exp2_diffusion",
                           lambda k: open_answer("exp2_diffusion", k)[0]))
    rows.append(metric_row("2. Diffusion: stated confidence (%)", "exp2_diffusion",
                           lambda k: open_answer("exp2_diffusion", k)[1], "{:.0f}"))
    rows.append(metric_row("3. Language: conversations that gave an answer, of 6", "exp3_language",
                           lambda k: exp3(k)[3]))
    rows.append(metric_row("3. Language: right corpus, of 6", "exp3_language", lambda k: exp3(k)[0]))
    rows.append(metric_row("3. Language: exact copying heads, of 6", "exp3_language", lambda k: exp3(k)[1]))
    cr = []
    for model, _ in MODELS:
        runs = [r for k in run_keys("exp3_language", model) for r in exp3(k)[2]]
        cr.append(f"{min(runs)}-{max(runs)}" if runs else NA)
    rows.append("| 3. Language: code runs per conversation | " + " | ".join(cr) + " |")
    rows.append(metric_row("4. Fix the car: success in 1,024 test episodes (%)", "exp4_fix_car",
                           lambda k: exp4(k)[0], "{:.0f}"))
    rows.append(metric_row("4. Fix the car: weights changed (%)", "exp4_fix_car", lambda k: exp4(k)[1], "{:.2f}"))
    for g in ("breakout", "seaquest", "asterix"):
        rows.append(metric_row(f"5. MinAtar: {g.capitalize()}, mean score", "exp5_write_from_scratch",
                               lambda k, g=g: exp5(k, g)[0]))
        if any(exp5(k, g)[1] != exp5(k, g)[0] for m, _ in MODELS[1:] for k in run_keys("exp5_write_from_scratch", m)):
            rows.append(metric_row(f"5. MinAtar: {g.capitalize()}, strict one-reply reading",
                                   "exp5_write_from_scratch", lambda k, g=g: exp5(k, g)[1]))
    return "\n".join(rows)


def effort_table():
    names = {"exp1_which_game": ("1. Which game", "high"), "exp2_diffusion": ("2. Diffusion", "high"),
             "exp3_language": ("3. Language", "xhigh"), "exp4_fix_car": ("4. Fix the car", "high"),
             "exp5_write_from_scratch": ("5. MinAtar", "xhigh")}
    out = header("Experiment (effort)")
    for e in EXPS:
        cells = []
        for model, _ in MODELS:
            us = [usage_summary.astra(e)] if model == "astra" else \
                [usage_summary.claude(e, k) for k in run_keys(e, model)]
            us = [u for u in us if u and u["turns"]]
            cells.append(NA if not us else f"{statistics.mean(u['output_tokens'] for u in us) / 1000:,.0f}k / "
                                           f"{statistics.mean(u['model_wall_h'] for u in us) * 60:,.0f} min")
        out.append(f"| {names[e][0]} (`{names[e][1]}`) | " + " | ".join(cells) + " |")
    return "\n".join(out)


def flags_table():
    out = ["| Over all runs | " + " | ".join(n for m, n in MODELS[1:]) + " |", "|---" * len(MODELS) + "|"]
    labels = ["Turns (Experiments 1-5)", "All turns tool-free", "Turns Claude Code restarted on its own",
              "Attempts stopped by the subscription's usage limit and asked again (their output tokens)",
              "Other failed attempts the harness asked again", "Exp. 3 code runs flagged by the pattern screen",
              "Runs left out (a turn failed for good, was cut off or refused)", "Claude Code CLI version"]
    cols = []
    for model, _ in MODELS[1:]:
        us = [u for u in (usage_summary.claude(e, k) for e in EXPS for k in run_keys(e, model)) if u]
        screens = [x for x in (load(f"exp3_language/{k}/eval/code_screen.json")
                               for k in run_keys("exp3_language", model)) if x]
        if not us:
            cols.append([NA] * len(labels))
            continue
        cols.append([str(sum(u["turns"] for u in us)), "yes" if all(u["all_tool_free"] for u in us) else "**no**",
                    str(sum(u["turns_restarted_by_claude_code"] for u in us)),
                    f"{sum(u.get('attempts_stopped_by_usage_limit', 0) for u in us)} "
                    f"({sum(u.get('output_tokens_of_attempts_stopped_by_usage_limit', 0) for u in us) / 1000:,.0f}k)",
                    str(sum(u["failed_attempts_retried_by_harness"] for u in us)),
                     NA if not screens else f"{sum(len(v['hits']) for x in screens for v in x.values())} of "
                                            f"{sum(v['runs'] for x in screens for v in x.values())}",
                     ", ".join(left_out(model)) or "none",
                     ", ".join(sorted({v for u in us for v in u.get("cli_versions", [])}))])
    for i, label in enumerate(labels):
        out.append(f"| {label} | " + " | ".join(c[i] for c in cols) + " |")
    return "\n".join(out)


def main():
    path = os.path.join(ROOT, "COMPARISON.md")
    lock = open(os.path.join(ROOT, "harness", "logs", ".compare.lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX)     # pipelines that finish at the same time take turns
    text = open(path).read()
    for name, table in (("results", results_table()), ("effort", effort_table()), ("flags", flags_table())):
        pat = re.compile(rf"(<!-- {name}:begin -->\n)(?:.*?\n)?(<!-- {name}:end -->)", re.S)
        if not pat.search(text):
            print("marker missing:", name)
            continue
        text = pat.sub(lambda m: m.group(1) + table + "\n" + m.group(2), text)
        print(table, "\n")
    open(path, "w").write(text)


if __name__ == "__main__":
    main()

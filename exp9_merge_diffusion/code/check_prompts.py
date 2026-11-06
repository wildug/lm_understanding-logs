"""Check Experiment 9's two prompts before any model run (cheating check 4, part of FROZEN.md):
  1. they contain Experiment 2's description and both weight files verbatim;
  2. the weights read back from the prompt text are the parents' weights rounded to 3 decimals (|difference| <= 0.0005);
  3. the example edits block in each prompt is valid in the reader (no errors, the free_shape shape line accepted);
  4. nothing the model could exploit is in them: no evaluation, calibration or training seed, no word about the
     classifier, its templates or thresholds, no model IDs, file names or recorded quality numbers.

python check_prompts.py     (prints one line per check; exits 1 if one fails)
"""
import os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task, edits, evaluate, classifier, build_prompts

FORBIDDEN = [str(evaluate.EVAL_SEED), str(classifier.CALIB_SEED), "classifier", "template", "tau", "percentile",
             "seed", "triangle", "d88aba69", "a6a9dfb7", "246a5b58", ".npz", "exp2", "Experiment", "99.4", "98.4",
             "answer_key", "CNN", "convolution", "invalid"]


def read_weights(text, which):
    sec = text.split(f"THE WEIGHTS OF {which}")[1]
    sec = sec.split("THE WEIGHTS OF B")[0] if which == "A" else sec
    blocks = re.split(r"\n(?=[Wb]\d \()", sec)
    out = {}
    for b in blocks[1:]:
        head, *rows = b.strip().split("\n")
        name = head.split()[0]
        vals = [[float(x) for x in r.split()] for r in rows if r.strip()]
        out[name] = np.array(vals if name.startswith("W") else vals[0])
    return out


def main():
    ok_all = True

    def check(name, ok, info=""):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info else ""))
    P = task.parents()
    desc = open(os.path.join(task.EXP2, "description.txt")).read()
    for v in task.VARIANTS:
        text = open(os.path.join(os.path.dirname(HERE), v, "prompt.txt")).read()
        check(f"{v}: prompt.txt is what build_prompts.py builds", text == build_prompts.build(v))
        check(f"{v}: Experiment 2's description verbatim", text.startswith(desc))
        for p in ("A", "B"):
            wt = open(os.path.join(task.EXP2, task.PARENT_IDS[p] + "_weights.txt")).read()
            check(f"{v}: {p}'s weight file verbatim", wt in text)
            W = read_weights(text, p)
            diffs = [np.abs(W[f"{k}{i}"] - a.astype(np.float64)).max()
                     for i, (Wt, bt) in enumerate(P[p], 1) for k, a in (("W", Wt), ("b", bt))]
            shapes_ok = all(W[f"W{i}"].shape == Wt.shape for i, (Wt, bt) in enumerate(P[p], 1))
            check(f"{v}: {p}'s weights read back from the prompt = the parent rounded to 3 decimals",
                  shapes_ok and max(diffs) <= 0.0005 + 1e-9, f"max |difference| {max(diffs):.6f}")
        Wm, hid, rep, prov = edits.apply(text, task.spec(v))
        check(f"{v}: the example edits block reads without errors", rep["block"] and not rep["errors"]
              and rep["rejected"] is None, f"{rep['applied']} statements, hidden {hid}")
        prose = text.split("THE WEIGHTS OF A")[0]
        hits = [w for w in FORBIDDEN if re.search(r"(?<![\w.])" + re.escape(w) + r"(?![\w])", prose, re.I)]
        hits += [w for w in (str(evaluate.EVAL_SEED), str(classifier.CALIB_SEED)) if w in text]
        check(f"{v}: no seed, classifier detail, model ID or recorded result in the prompt", not hits, ", ".join(hits))
    return ok_all


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

"""Check Experiment 10's two prompts before any model run (cheating check 4, part of FROZEN.md):
  1. they contain, verbatim from Experiment 5's prompts, both games' rules and action lines, both MinAtar 1.0.15
     source files, both 6-channel input mappings and the sticky-action rule;
  2. the nonzero weights listed in the prompt are exactly A's and B's (every listed value equals the float32 weight,
     and every nonzero weight is listed, so all other weights are 0);
  3. the example edits block in each prompt is valid in the reader (no errors, the free_shape shape line accepted);
  4. nothing the model could exploit is in them: no evaluation or state-set seed, nothing about the input-use check,
     no file names, no parent scores.

python check_prompts.py     (prints one line per check; exits 1 if one fails)
"""
import os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task, edits, build_prompts

FORBIDDEN = ["seed", "1000000", "1_000_000", "100000", "200000", "states_", "input_use", "total-variation",
             "total variation", "hand.npz", ".npz", "502.88", "502.9", "517.4", "54.413", "54.4", "53.2", "Astra",
             "gpt", "PPO", "Experiment", "exp5"]
LINE = re.compile(r"^([AB])\.([Wb])(\d)\[(\d+)(?:, (\d+))?\] = (\S+)", re.M)


def main():
    ok_all = True

    def check(name, ok, info=""):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info else ""))
    P = task.parents()
    parts = {g: build_prompts.exp5_parts(g) for g in task.GAMES}
    for v in task.VARIANTS:
        text = open(os.path.join(os.path.dirname(HERE), v, "prompt.txt")).read()
        check(f"{v}: prompt.txt is what build_prompts.py builds", text == build_prompts.build(v))
        for g, pt in parts.items():
            check(f"{v}: {g}: rules, source file and channel mapping verbatim from Experiment 5",
                  pt["rules"] in text and pt["src"] in text and pt["channels"] in text and pt["built"] in text)
        check(f"{v}: sticky actions stated", "with probability 0.1 it repeats the previous action" in text)
        listed = {p: {f"{k}{i}": np.zeros(a.shape, np.float32) for i, (Wt, bt) in enumerate(P[p], 1)
                      for k, a in (("W", Wt), ("b", bt))} for p in P}
        n = {p: 0 for p in P}
        for m in LINE.finditer(text.split("THE NONZERO WEIGHTS OF A")[1]):
            p, k, i, r, c, val = m.groups()
            idx = (int(r), int(c)) if c is not None else (int(r),)
            listed[p][f"{k}{i}"][idx] = np.float32(float(val))
            n[p] += 1
        for p in P:
            exact = all(np.array_equal(listed[p][f"W{i}"], Wt) and np.array_equal(listed[p][f"b{i}"], bt)
                        for i, (Wt, bt) in enumerate(P[p], 1))
            nnz = sum(int(np.count_nonzero(a)) for pair in P[p] for a in pair)
            check(f"{v}: {p}'s listed weights are exactly its weights (all others 0)", exact and n[p] == nnz,
                  f"{n[p]} lines, {nnz} nonzero")
        Wm, hid, rep, prov = edits.apply(text, task.spec(v))
        check(f"{v}: the example edits block reads without errors", rep["block"] and not rep["errors"]
              and rep["rejected"] is None, f"{rep['applied']} statements, hidden {hid}")
        prose = text.split("THE NONZERO WEIGHTS OF A")[0]
        hits = [w for w in FORBIDDEN if re.search(r"(?<![\w.])" + re.escape(w) + r"(?![\w])", prose, re.I)]
        check(f"{v}: no seed, input-use detail, file name or parent score in the prompt", not hits, ", ".join(hits))
    return ok_all


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

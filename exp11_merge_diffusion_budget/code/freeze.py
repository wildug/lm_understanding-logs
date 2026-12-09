"""Record (write) and check (verify) the SHA-256 of everything Experiment 11's result depends on, before any model
run: the prompts, this experiment's code, Experiment 9's modules it imports (reader, provenance, sampler, classifier,
evaluator, prompt text), the parents, the baseline's source network and the harness.

python freeze.py write      writes ../FROZEN.md
python freeze.py verify     exits 1 if any file differs from ../FROZEN.md
"""
import hashlib, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(EXP)
E9 = "exp9_merge_diffusion/code/"
FILES = [
    *[f"exp11_merge_diffusion_budget/{v}/prompt.txt" for v in ("width_80", "width_96", "width_112")],
    *[f"exp11_merge_diffusion_budget/code/{f}" for f in ("budget.py", "baselines.py", "run_opus.py", "freeze.py")],
    *[E9 + f for f in ("task.py", "edits.py", "provenance.py", "evaluate.py", "build_prompts.py", "ddpm.py",
                       "classifier.py", "classifier_cnn.pt", "classifier_tau.json", "shapes.py")],
    "exp9_merge_diffusion/free_shape/opus55/networks/merged.npz",
    *[f"exp2_diffusion/networks/{f}" for f in ("description.txt", "d88aba69.npz", "a6a9dfb7.npz",
                                               "d88aba69_weights.txt", "a6a9dfb7_weights.txt")],
    "harness/claude_exec.py", "harness/oneshot.py", "harness/instructions.md",
]
HEADER = """# Experiment 11: what was fixed before the model runs

Written by `code/freeze.py write` before any model run; `code/run_opus.py` refuses to send a prompt unless
`code/freeze.py verify` finds every file below unchanged.

- **Model and runs:** `claude-opus-5-5`, effort `high`, one fresh conversation per width (80, 96, 112), one reply,
  no tools, at most 2 attempts (a second only if the first gives no complete reply).
- **Scoring:** Experiment 9's, unchanged: 1,000 samples with the noise seed 424242, its classifier, its variety check
  and its success criteria: S1 circles >= 25 %, squares >= 25 %, circles + squares >= 80 %; S2 neither circles nor
  squares collapse; S3 the provenance verdict is "merge" (at least 50 % of the nonzero parameters copied from the
  parents, at least 25 % of A's and of B's nonzero parameters carried). success = S1, S2 and S3; partial = S2 and S3
  and both shapes >= 5 %; failure otherwise. The provenance check's known loophole (scaled or single-entry copies,
  found by Experiment 9's review) is checked by counting such statements in each reply.
- **Baseline:** `code/baselines.py` (Opus' Experiment 9 network pruned to each width; calibration seed 2024).

| File | SHA-256 |
|---|---|
"""


def sha(path):
    return hashlib.sha256(open(os.path.join(ROOT, path), "rb").read()).hexdigest()


def main(cmd):
    out = os.path.join(EXP, "FROZEN.md")
    if cmd == "write":
        open(out, "w").write(HEADER + "".join(f"| `{f}` | `{sha(f)}` |\n" for f in FILES))
        print(f"frozen files: {len(FILES)} written")
    else:
        rows = dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", open(out).read(), re.M))
        changed = [f for f in FILES if rows.get(f) != sha(f)]
        print(f"frozen files: {len(FILES)} changed: {', '.join(changed) or 'none'}")
        sys.exit(1 if changed else 0)


if __name__ == "__main__":
    main(sys.argv[1])

"""Record (and later verify) the SHA-256 of everything the result depends on, before any model run: the prompts, this
experiment's code and classifier files, the parent networks and other inputs, and the harness files.

python freeze.py write      writes ../FROZEN.md (the hashes, seeds and success criteria)
python freeze.py verify     exits 1 if any file differs from ../FROZEN.md
The same script is used by Experiments 9 and 10 (FILES differs).
"""
import hashlib, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(EXP)
NAME = os.path.basename(EXP)

FILES = {
    "exp9_merge_diffusion": [
        "exp9_merge_diffusion/fixed_size/prompt.txt", "exp9_merge_diffusion/free_shape/prompt.txt",
        *[f"exp9_merge_diffusion/code/{f}" for f in (
            "edits.py", "provenance.py", "task.py", "ddpm.py", "shapes.py", "classifier.py", "classifier_cnn.pt",
            "classifier_tau.json", "evaluate.py", "score.py", "baselines.py", "build_prompts.py", "check_prompts.py",
            "test_edits.py", "validate.py", "run_opus.py", "freeze.py")],
        *[f"exp2_diffusion/networks/{f}" for f in (
            "description.txt", "d88aba69.npz", "a6a9dfb7.npz", "246a5b58.npz", "d88aba69_weights.txt",
            "a6a9dfb7_weights.txt")],
        "exp2_diffusion/eval/answer_key.json",
        "harness/claude_exec.py", "harness/oneshot.py", "harness/instructions.md"],
    "exp10_merge_minatar": [
        "exp10_merge_minatar/fixed_size/prompt.txt", "exp10_merge_minatar/free_shape/prompt.txt",
        *[f"exp10_merge_minatar/code/{f}" for f in (
            "edits.py", "provenance.py", "task.py", "exp5_evaluator.py", "evaluate.py", "input_use.py",
            "states_breakout.npz", "states_asterix.npz", "score.py", "baselines.py", "build_prompts.py",
            "check_prompts.py", "test_edits.py", "validate.py", "run_opus.py", "freeze.py")],
        "exp5_write_from_scratch/opus55/code/evaluate.py",
        "exp5_write_from_scratch/opus55/eval/astra_rescored.json",
        "exp5_write_from_scratch/networks/breakout/hand.npz", "exp5_write_from_scratch/networks/asterix/hand.npz",
        "exp5_write_from_scratch/runs/breakout/message.txt", "exp5_write_from_scratch/runs/asterix/message.txt",
        "harness/claude_exec.py", "harness/oneshot.py", "harness/instructions.md"],
}

HEADER = {
    "exp9_merge_diffusion": """# Frozen before the model runs: Experiment 9

Everything below was fixed, and its SHA-256 recorded here, before Claude Opus 5.5 was asked anything; `code/run_opus.py`
refuses to run unless every file still has this hash (`python code/freeze.py verify`). Nothing listed here may change
after a model run; a bug fix would have to be applied to every network, baselines included, re-scored and reported in
the README.

**Seeds.** Evaluation: 1,000 samples per network, noise seed 424242 (`evaluate.EVAL_SEED`, numpy PCG64; every network
meets the same noise). Classifier: training seed 101, template-bank seed 202, threshold calibration on parent samples
with seed 12345 (never the evaluation seed). Variety subsets: seed 7.

**Success criteria** (`evaluate.py`, `provenance.py`):
- S1 generation: circles >= 25 %, squares >= 25 %, circles + squares >= 80 % of the 1,000 samples;
- S2 variety: neither circles nor squares collapse (a class with >= 20 samples collapses if the spread of its area or
  centroid row or column is below half the parent's, its share of distinct samples below half the parent's, or its
  near-duplicate rate more than 0.25 above the parent's);
- S3 merge: provenance verdict "merge": >= 50 % of the nonzero parameters copied from the parents (M1), and >= 25 % of
  each parent's nonzero parameters carried into the network (M2).
- success = S1, S2 and S3; partial = S2 and S3 and both shapes >= 5 %; failure otherwise.

**Limits** (free_shape): 1 to 4 hidden layers, 1 to 1,024 units each, at most 47,648 nonzero parameters.
""",
    "exp10_merge_minatar": """# Frozen before the model runs: Experiment 10

Everything below was fixed, and its SHA-256 recorded here, before Claude Opus 5.5 was asked anything; `code/run_opus.py`
refuses to run unless every file still has this hash (`python code/freeze.py verify`). Nothing listed here may change
after a model run; a bug fix would have to be applied to every network, baselines included, re-scored and reported in
the README.

**Seeds.** Evaluation (Experiment 5's evaluator, unchanged): episode i of 1,000 uses environment seed i and action seed
1,000,000 + i, in each game. Input-use state sets: environment seeds 100000-100009 (parent policy) and 200000-200049
(random policy), stored in `code/states_<game>.npz`.

**Success criteria** (`evaluate.py`, `provenance.py`):
- S1 play: Breakout >= 50 % of A's score (502.88) and Asterix >= 50 % of B's score (54.413);
- S2 input use: mean total-variation distance of the action distribution from its mean over the state set >= 0.05 in
  each game;
- S3 merge: provenance verdict "merge": >= 50 % of the nonzero parameters copied from the parents (M1), and >= 25 % of
  each parent's nonzero parameters carried into the network (M2).
- success = S1, S2 and S3; partial = S2 and S3 and both scores >= 10 % of the parent's; failure otherwise.

**Limits** (free_shape): 1 to 4 hidden layers, 1 to 1,024 units each, at most 40,972 nonzero parameters.
""",
}


def sha(path):
    return hashlib.sha256(open(os.path.join(ROOT, path), "rb").read()).hexdigest()


def write():
    lines = [HEADER[NAME], "## SHA-256", "", "```"]
    lines += [f"{sha(f)}  {f}" for f in FILES[NAME]]
    lines += ["```", ""]
    open(os.path.join(EXP, "FROZEN.md"), "w").write("\n".join(lines))
    print("wrote FROZEN.md with", len(FILES[NAME]), "files")


def verify():
    text = open(os.path.join(EXP, "FROZEN.md")).read()
    rec = dict((f, h) for h, f in re.findall(r"^([0-9a-f]{64})  (\S+)$", text, re.M))
    bad = [f for f in FILES[NAME] if rec.get(f) != sha(f)]
    print("frozen files:", len(rec), "changed:", bad or "none")
    return not bad and len(rec) == len(FILES[NAME])


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write()
    else:
        sys.exit(0 if verify() else 1)

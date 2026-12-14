"""Experiment 13: Experiment 10's merge (Astra's Breakout network A + Astra's Asterix network B -> one network that
plays both) done in the latent space of Theta instead of by a language model.

  width 32 = Experiment 10's fixed_size (the parents' shape, 600 -> 32 -> 32 -> 6, tanh)
  width 64 = Experiment 10's free_shape at the shape its task names: both parents side by side, hidden = [64, 64].
             Experiment 10 allowed at most 40,972 nonzero parameters there; a decoded network is dense (43,014),
             the `_masked` networks keep only the union of the two padded parents' supports (40,966).

The method is Experiment 12's (../../exp12_theta_merge_diffusion/code/theta_merge.py), the scoring Experiment 10's.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(EXP)
NAME = "Experiment 13"
EXP10 = os.path.join(ROOT, "exp10_merge_minatar")
sys.path.append(os.path.join(EXP10, "code"))
import task as task10   # Experiment 10's parents and limits

N_IN, N_OUT, H_PARENT = task10.N_IN, task10.N_OUT, 32
WIDTHS = [32, 64]
VARIANT = {32: "fixed_size", 64: "free_shape"}
NONZERO_BUDGET = {64: task10.BUDGET}        # 40,972
LAPE = os.path.join(EXP, "lape", "vectors.npz")
MATCHING = "exp10_merge_minatar/baselines/edits/weight_matching.json"
SCORER = "minatar"

E12 = "exp12_theta_merge_diffusion/code/"
FROZEN = [
    *[f"exp13_theta_merge_minatar/code/{f}" for f in ("config.py", "run_theta.py", "score.py")],
    *[E12 + f for f in ("theta_merge.py", "lape.py", "freeze.py")],
    "exp13_theta_merge_minatar/lape/vectors.npz",
    *[f"exp10_merge_minatar/code/{f}" for f in ("task.py", "edits.py", "evaluate.py", "exp5_evaluator.py",
                                                "input_use.py", "states_breakout.npz", "states_asterix.npz")],
    "exp5_write_from_scratch/opus55/code/evaluate.py",
    MATCHING,
    "exp5_write_from_scratch/networks/breakout/hand.npz", "exp5_write_from_scratch/networks/asterix/hand.npz",
]


def parents():
    return task10.parents()


def perms():
    d = json.load(open(os.path.join(ROOT, MATCHING)))
    return d["perm1"], d["perm2"]

"""Experiment 12: Experiment 9's merge (circle model A + square model B -> one network that draws both) done in the
latent space of Theta instead of by a language model.

  width 64  = Experiment 9's fixed_size (the parents' shape, 160 -> 64 -> 64 -> 144)
  width 128 = Experiment 9's free_shape at the shape its task names: both parents side by side, hidden = [128, 128].
              Experiment 9 allowed at most 47,648 nonzero parameters there; a decoded network is dense (55,696),
              the `_masked` networks keep only the union of the two padded parents' supports (47,504).
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(EXP)
NAME = "Experiment 12"
EXP9 = os.path.join(ROOT, "exp9_merge_diffusion")
sys.path.append(os.path.join(EXP9, "code"))
import task as task9   # Experiment 9's parents and limits

N_IN, N_OUT, H_PARENT = task9.N_IN, task9.N_OUT, 64
WIDTHS = [64, 128]
VARIANT = {64: "fixed_size", 128: "free_shape"}
NONZERO_BUDGET = {128: task9.BUDGET}        # 47,648
LAPE = os.path.join(EXP, "lape", "vectors.npz")
MATCHING = "exp9_merge_diffusion/baselines/edits/weight_matching.json"
SCORER = "diffusion"

FROZEN = [
    *[f"exp12_theta_merge_diffusion/code/{f}" for f in ("theta_merge.py", "lape.py", "config.py", "run_theta.py",
                                                        "score.py", "freeze.py")],
    "exp12_theta_merge_diffusion/lape/vectors.npz",
    *[f"exp9_merge_diffusion/code/{f}" for f in ("task.py", "edits.py", "evaluate.py", "ddpm.py", "classifier.py",
                                                 "classifier_cnn.pt", "classifier_tau.json", "shapes.py")],
    MATCHING,
    "exp2_diffusion/networks/d88aba69.npz", "exp2_diffusion/networks/a6a9dfb7.npz",
]


def parents():
    return task9.parents()


def perms():
    d = json.load(open(os.path.join(ROOT, MATCHING)))
    return d["perm1"], d["perm2"]

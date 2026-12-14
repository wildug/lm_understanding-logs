"""Experiment 14: Experiment 11's merge (circle model A + square model B in a network too small to hold both side by
side: 160 -> H -> H -> 144, H = 80, 96, 112) done in the latent space of Theta. Parent A sits in units 0-63, parent B
in units H-64 .. H-1 of the padded networks, so they overlap in 128 - H units (48, 32, 16).

The method is Experiment 12's (../../exp12_theta_merge_diffusion/code/theta_merge.py), the scoring Experiment 9's.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(EXP)
NAME = "Experiment 14"
sys.path.append(os.path.join(ROOT, "exp9_merge_diffusion", "code"))
import task as task9   # Experiment 9's parents

N_IN, N_OUT, H_PARENT = task9.N_IN, task9.N_OUT, 64
WIDTHS = [80, 96, 112]
VARIANT = {80: "width_80", 96: "width_96", 112: "width_112"}
NONZERO_BUDGET = {}
LAPE = os.path.join(EXP, "lape", "vectors.npz")
SCORER = "diffusion"

E12 = "exp12_theta_merge_diffusion/code/"
FROZEN = [
    *[f"exp14_theta_merge_diffusion_budget/code/{f}" for f in ("config.py", "run_theta.py")],
    *[E12 + f for f in ("theta_merge.py", "lape.py", "score.py", "freeze.py")],
    "exp14_theta_merge_diffusion_budget/lape/vectors.npz",
    *[f"exp9_merge_diffusion/code/{f}" for f in ("task.py", "edits.py", "evaluate.py", "ddpm.py", "classifier.py",
                                                 "classifier_cnn.pt", "classifier_tau.json", "shapes.py")],
    "exp2_diffusion/networks/d88aba69.npz", "exp2_diffusion/networks/a6a9dfb7.npz",
]


def parents():
    return task9.parents()


def perms():
    return None

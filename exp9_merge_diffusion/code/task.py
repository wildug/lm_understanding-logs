"""Experiment 9: the two parents, the two variants (fixed_size, free_shape) and their limits.

Parent A = Experiment 2's circle model (d88aba69), parent B = its square model (a6a9dfb7): MLP 160 -> 64 -> 64 -> 144,
ReLU, 23,824 parameters each.
  fixed_size: the merged network is 160 -> 64 -> 64 -> 144 (the parents' shape).
  free_shape: 1 to 4 hidden layers of 1 to 1,024 units each, at most 47,648 nonzero parameters (A's and B's
              parameter counts added; the side-by-side stack of both parents has 47,504 nonzero parameters, the two
              output biases being added into one).
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edits

EXP2 = os.path.join(HERE, "..", "..", "exp2_diffusion", "networks")
PARENT_IDS = {"A": "d88aba69", "B": "a6a9dfb7"}          # A: circles, B: squares
TRIANGLE_ID = "246a5b58"                                  # used only to validate the classifier
N_IN, N_OUT, HIDDEN = 160, 144, [64, 64]
ACT = "relu"
PARAMS = 160 * 64 + 64 + 64 * 64 + 64 + 64 * 144 + 144   # 23,824
BUDGET = 2 * PARAMS                                       # 47,648
MAX_LAYERS, MAX_WIDTH = 4, 1024
VARIANTS = ("fixed_size", "free_shape")


def load_npz(path):
    z = np.load(path)
    n = sum(1 for k in z.files if k.startswith("W"))
    return [(z[f"W{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)) for i in range(1, n + 1)]


def parents():
    return {p: load_npz(os.path.join(EXP2, i + ".npz")) for p, i in PARENT_IDS.items()}


def spec(variant):
    return edits.Spec(N_IN, N_OUT, HIDDEN, variant == "free_shape", parents(),
                      budget=BUDGET if variant == "free_shape" else None, max_layers=MAX_LAYERS, max_width=MAX_WIDTH)


def save(W, path):
    np.savez(path, **{k: v.astype(np.float32) for k, v in W.items()})


def load(path):
    z = np.load(path)
    return {k: z[k].astype(np.float32) for k in z.files}

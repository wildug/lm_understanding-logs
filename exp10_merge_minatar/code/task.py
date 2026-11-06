"""Experiment 10: the two parents, the two variants (fixed_size, free_shape) and their limits.

Parent A = Astra's Breakout network, parent B = Astra's Asterix network (Experiment 5,
../../exp5_write_from_scratch/networks/{breakout,asterix}/hand.npz): MLP 600 -> 32 -> 32 -> 6, tanh, 20,486
parameters each (815 and 637 of them nonzero).
  fixed_size: the merged network is 600 -> 32 -> 32 -> 6 (the parents' shape).
  free_shape: 1 to 4 hidden layers of 1 to 1,024 units each, at most 40,972 nonzero parameters (A's and B's
              parameter counts added).
Networks with two hidden layers are stored in Experiment 5's hand.npz format (any widths), so that Experiment 5's
evaluator reads them unchanged; other depths are stored as W1, b1, ..., W{L+1}, b{L+1}.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edits

EXP5 = os.path.join(HERE, "..", "..", "exp5_write_from_scratch")
PARENT_GAMES = {"A": "breakout", "B": "asterix"}
GAMES = ("breakout", "asterix")
N_IN, N_OUT, HIDDEN = 600, 6, [32, 32]
ACT = "tanh"
PARAMS = 600 * 32 + 32 + 32 * 32 + 32 + 32 * 6 + 6      # 20,486
BUDGET = 2 * PARAMS                                       # 40,972
MAX_LAYERS, MAX_WIDTH = 4, 1024
VARIANTS = ("fixed_size", "free_shape")
NPZ_NAMES = {"W1": "actor/dense1/kernel", "b1": "actor/dense1/bias", "W2": "actor/dense2/kernel",
             "b2": "actor/dense2/bias", "W3": "actor/logits/kernel", "b3": "actor/logits/bias"}


def load(path):
    z = np.load(path)
    if NPZ_NAMES["W1"] in z.files:
        return {k: z[v].astype(np.float32) for k, v in NPZ_NAMES.items()}
    return {k: z[k].astype(np.float32) for k in z.files}


def save(W, path):
    n = sum(1 for k in W if k.startswith("W"))
    if n == 3:
        np.savez(path, **{NPZ_NAMES[k]: v.astype(np.float32) for k, v in W.items()})
    else:
        np.savez(path, **{k: v.astype(np.float32) for k, v in W.items()})


def layers(W):
    return edits.layers(W)


def parents():
    out = {}
    for p, g in PARENT_GAMES.items():
        W = load(os.path.join(EXP5, "networks", g, "hand.npz"))
        out[p] = [(W[f"W{i}"], W[f"b{i}"]) for i in (1, 2, 3)]
    return out


def spec(variant):
    return edits.Spec(N_IN, N_OUT, HIDDEN, variant == "free_shape", parents(),
                      budget=BUDGET if variant == "free_shape" else None, max_layers=MAX_LAYERS, max_width=MAX_WIDTH)

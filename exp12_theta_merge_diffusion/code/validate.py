"""Checks of the exact (weight-space) part of Experiments 12-14, before anything is decoded with Theta.

1. Each padded parent computes exactly its parent's function: the largest difference of the outputs on 2,000 random
   inputs (standard normal; ReLU for the diffusion models, tanh for the MinAtar policies).
2. The weight-space controls equal the earlier experiment's baselines, which were written as edit scripts:
   w_mean = `average`, w_matched_mean = `matched_average` (parents' width), w_sum = `stack_sum` (twice the width).

python validate.py      (in the experiment's code/ folder; numpy only)
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd())
sys.path.insert(1, HERE)
import config, theta_merge as tm


def forward(W, x, act):
    h = act(x @ W["W1"].astype(np.float64) + W["b1"])
    h = act(h @ W["W2"].astype(np.float64) + W["b2"])
    return h @ W["W3"].astype(np.float64) + W["b3"]


def main():
    P = config.parents()
    act = (lambda v: np.maximum(v, 0.0)) if config.SCORER == "diffusion" else np.tanh
    x = np.random.default_rng(0).standard_normal((2000, config.N_IN))
    h = config.H_PARENT
    lines = [f"{config.NAME}: parents {config.N_IN} -> {h} -> {h} -> {config.N_OUT}, widths {config.WIDTHS}"]
    ref = {p: forward({k: a for (W, b), i in zip(P[p], (1, 2, 3)) for k, a in ((f"W{i}", W), (f"b{i}", b))}, x, act)
           for p in "AB"}
    for H in config.WIDTHS:
        PA, SA = tm.pad(P["A"], H, 0)
        PB, SB = tm.pad(P["B"], H, H - h)
        union = sum(int((SA[k] | SB[k]).sum()) for k in tm.NAMES)
        lines.append(f"width {H}: {sum(PA[k].size for k in tm.NAMES):,} parameters, union of the supports {union:,}, "
                     f"overlap {max(0, 2 * h - H)} units; padded A vs A: max |difference| "
                     f"{np.abs(forward(PA, x, act) - ref['A']).max():.3g}, padded B vs B: "
                     f"{np.abs(forward(PB, x, act) - ref['B']).max():.3g}")
        if not hasattr(config, "MATCHING"):
            continue
        old = os.path.join(config.ROOT, os.path.dirname(os.path.dirname(config.MATCHING)), "networks")
        loader = sys.modules["task"].load
        pairs = []
        if H == h:
            PBm, _ = tm.pad(tm.permute(P["B"], *config.perms()), H, 0)
            pairs = [("w_mean", tm.combine((0.5, 0.5), PA, PB), "average"),
                     ("w_matched_mean", tm.combine((0.5, 0.5), PA, PBm), "matched_average")]
            lines.append(f"width {H}: permuted B vs B: max |difference| "
                         f"{np.abs(forward(PBm, x, act) - ref['B']).max():.3g}")
        elif H == 2 * h:
            pairs = [("w_sum", tm.combine((1, 1), PA, PB), "stack_sum")]
        for name, W, base in pairs:
            O = loader(os.path.join(old, base + ".npz"))
            d = max(float(np.abs(W[k].astype(np.float64) - O[k]).max()) for k in tm.NAMES)
            lines.append(f"width {H}: {name} vs the earlier baseline `{base}`: max |difference| {d:.3g}")
    open(os.path.join(config.EXP, "validation.log"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Experiment 11's baseline without a language model: Opus 5.5's working merge from Experiment 9 (free_shape, twice
the parameters: A in hidden units 0-63, B in 64-127, its switch in 128-131 / 128-130) pruned mechanically to each
width H.

Rule (fixed before any model run, no tuning): the switch units are always kept; the other H - 4 (first layer) and
H - 3 (second layer) slots are split equally between A's and B's units (A gets the odd one); within each parent the
units with the largest importance = mean activation x L2 norm of the outgoing weights are kept, the activation
averaged over all steps of 200 samples of the network itself with the calibration seed 2024 (not the evaluation
seed). The first layer is pruned first, the second layer's importances are then measured on the pruned network. No
bias compensation. The result is scored with Experiment 9's evaluator (S1 generation, S2 variety); S3 (provenance)
does not apply, since the network is derived from Opus' reply and not written as edits.

python baselines.py        writes ../baselines/networks/opus2x_pruned_<H>.npz and ../baselines/eval/opus2x_pruned_<H>.json
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget
import task, ddpm, evaluate   # Experiment 9's

SOURCE = os.path.join(budget.ROOT, "exp9_merge_diffusion", "free_shape", "opus55", "networks", "merged.npz")
CAL_SEED, CAL_N = 2024, 200
SWITCH = {1: list(range(128, 132)), 2: list(range(128, 131))}
PARENT_UNITS = {"A": list(range(0, 64)), "B": list(range(64, 128))}


def mean_activations(W, layer):
    """Mean ReLU output of each unit of hidden layer `layer` over all steps of CAL_N samples (the sampler's own
    trajectories, as in ddpm.sample)."""
    L = [(W[f"W{i}"].astype(np.float64), W[f"b{i}"].astype(np.float64)) for i in (1, 2, 3)]
    rng = np.random.Generator(np.random.PCG64(CAL_SEED))
    x = rng.standard_normal((CAL_N, 144))
    tot, steps = np.zeros(L[layer - 1][0].shape[1]), 0
    for t in range(ddpm.T - 1, -1, -1):
        h = np.concatenate([x, ddpm.time_embedding(t, CAL_N)], axis=1)
        for i, (Wl, bl) in enumerate(L[:-1], 1):
            h = np.maximum(h @ Wl + bl, 0.0)
            if i == layer:
                tot += h.mean(0)
        x0 = np.clip(h @ L[-1][0] + L[-1][1], -1.0, 1.0)
        steps += 1
        if t == 0:
            break
        ab, abp, be, al = ddpm.ABAR[t], ddpm.ABAR[t - 1], ddpm.BETAS[t], ddpm.ALPHAS[t]
        x = ((np.sqrt(abp) * be / (1 - ab)) * x0 + (np.sqrt(al) * (1 - abp) / (1 - ab)) * x
             + np.sqrt(be * (1 - abp) / (1 - ab)) * rng.standard_normal((CAL_N, 144)))
    return tot / steps


def prune(W, layer, keep):
    keep = sorted(keep)
    W = dict(W)
    W[f"W{layer}"], W[f"b{layer}"] = W[f"W{layer}"][:, keep], W[f"b{layer}"][keep]
    W[f"W{layer + 1}"] = W[f"W{layer + 1}"][keep, :]
    return W


def pruned(H):
    W = task.load(SOURCE)
    assert W["W1"].shape == (160, 132) and W["W2"].shape == (132, 131)
    kept = {}
    for layer in (1, 2):
        imp = mean_activations(W, layer) * np.linalg.norm(W[f"W{layer + 1}"].astype(np.float64), axis=1)
        slots = H - len(SWITCH[layer])
        n = {"A": (slots + 1) // 2, "B": slots // 2}
        # units are indexed in the current (already pruned) network; layer 2 has not been pruned yet when chosen
        keep = list(SWITCH[layer])
        for p, units in PARENT_UNITS.items():
            keep += sorted(units, key=lambda u: -imp[u])[:n[p]]
        kept[layer] = sorted(keep)
        W = prune(W, layer, keep)
    return W, kept


def main():
    out = os.path.join(budget.EXP, "baselines")
    os.makedirs(os.path.join(out, "networks"), exist_ok=True)
    os.makedirs(os.path.join(out, "eval"), exist_ok=True)
    for v, H in budget.WIDTHS.items():
        W, kept = pruned(H)
        name = f"opus2x_pruned_{H}"
        task.save(W, os.path.join(out, "networks", name + ".npz"))
        ev, X, res = evaluate.score(W)
        evaluate.write_samples(X, res, os.path.join(out, "eval", name))
        v_ = evaluate.verdict(ev, {"is_merge": True, "verdict": "n/a"})
        rec = {"baseline": name, "width": H, "source": os.path.relpath(SOURCE, budget.ROOT), "kept_units": kept,
               "eval": ev, "S1_generation": v_["S1_generation"], "S2_variety": v_["S2_variety"],
               "note": "S3 (provenance) does not apply: derived from Opus' Experiment 9 network, not written as edits"}
        json.dump(rec, open(os.path.join(out, "eval", name + ".json"), "w"), indent=1)
        c = ev["classified_as"]
        print(f"{name}: circle {c['circle']:.3f} square {c['square']:.3f} triangle {c['triangle']:.3f} "
              f"invalid {c['invalid']:.3f}; S1 {v_['S1_generation']} S2 {v_['S2_variety']}", flush=True)


if __name__ == "__main__":
    main()

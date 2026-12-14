"""Experiment 15, diffusion part, Theta side: interpolation paths between the circle model A and the square model B
of Experiments 9 and 12 (ReLU MLPs 160 -> 64 -> 64 -> 144), in weight space and in Theta's latent space.

lam = 0, 0.1, ..., 1 is the weight of A (lam = 1 is A, lam = 0 is B). Bm is B with its hidden units reordered by
Experiment 9's weight matching (the same function as B).
  w_lerp, w_matched_lerp            lam * A + (1 - lam) * B (or Bm)
  lat_lerp_r<r>                     decode(lam * z_A + (1 - lam) * z_B), r = 0, 10, 100 refinement steps
  lat_lerp_delta_r<r>               w_lerp + [decode(z_lam) - lam * decode(z_A) - (1 - lam) * decode(z_B)]
  lat_slerp_r100                    decode(token-wise spherical interpolation of z_A and z_B)
  lat_matched_lerp_r100, lat_matched_lerp_delta_r100     the same with Bm
Writes ../ddpm/networks/<path>/lam_<lam>.npz and ../ddpm/networks.json. Theta, its conditioning vectors and the
refinement are Experiment 12's code, unchanged.

<theta env>/bin/python ddpm_theta.py        (GPU, about 12 minutes)
"""
import os, sys, time
import numpy as np
import torch
import gpt2_common as g                 # only for dump()
import theta_big as tb                  # puts Experiment 12's code folder on sys.path
import theta_merge as tm
import config as c12                    # Experiment 12's parents, matching and conditioning vectors
from paths import CACHE, E12, EXP

LEVELS = tm.REFINE_STEPS                # (0, 10, 100)
LAMS = [round(0.1 * i, 1) for i in range(11)]
OUT = os.path.join(EXP, "ddpm", "networks")


def main():
    P, perms = c12.parents(), c12.perms()
    W = {"A": tm.pad(P["A"], 64, 0)[0], "B": tm.pad(P["B"], 64, 0)[0],
         "Bm": tm.pad(tm.permute(P["B"], *perms), 64, 0)[0]}
    th = tm.Theta(c12.LAPE)
    Z, traces = {}, {}
    for s in W:
        t0 = time.time()
        Z[s], traces[s] = th.refine(W[s], steps=LEVELS)
        print(f"latents of {s}: error after {LEVELS} steps {[round(traces[s][r], 5) for r in LEVELS]}, "
              f"{time.time() - t0:.0f} s", flush=True)
    os.makedirs(os.path.join(CACHE, "ddpm_latents"), exist_ok=True)
    torch.save({s: {r: z for r, z in Z[s].items()} for s in Z}, os.path.join(CACHE, "ddpm_latents", "width_64.pt"))
    rec = {"lams": LAMS, "convention": "lam = weight of A (circles); lam = 0 is B (squares)", "paths": {},
           "refinement_error": {s: [float(f"{v:.6g}") for v in tr] for s, tr in traces.items()}}

    def put(path, lam, net, ref, z=None):
        d = os.path.join(OUT, path)
        os.makedirs(d, exist_ok=True)
        tm.save(net, os.path.join(d, f"lam_{lam:.1f}.npz"))
        rec["paths"].setdefault(path, {})[f"{lam:.1f}"] = {
            "rel_sq_error_vs_weight_path": tm.rel_error(net, ref)["all"] if any(np.any(v) for v in ref.values()) else None,
            **({"rms_latent": float(z[:275].pow(2).mean().sqrt())} if z is not None else {})}

    for lam in LAMS:
        ref = {"B": tm.combine((lam, 1 - lam), W["A"], W["B"]), "Bm": tm.combine((lam, 1 - lam), W["A"], W["Bm"])}
        put("w_lerp", lam, ref["B"], ref["B"])
        put("w_matched_lerp", lam, ref["Bm"], ref["Bm"])
        for r in LEVELS:
            for other, tag in (("B", ""), ("Bm", "_matched")):
                if other == "Bm" and r != max(LEVELS):
                    continue
                zA, zB = Z["A"][r], Z[other][r]
                dA, dB = th.decode(zA, W["A"]), th.decode(zB, W["A"])
                z = lam * zA + (1 - lam) * zB
                d = th.decode(z, W["A"])
                put(f"lat{tag}_lerp_r{r}", lam, d, ref[other], z)
                delta = {k: (ref[other][k].astype(np.float64) + d[k] - lam * dA[k] - (1 - lam) * dB[k]).astype(np.float32)
                         for k in tm.NAMES}
                put(f"lat{tag}_lerp_delta_r{r}", lam, delta, ref[other], z)
                if other == "B" and r == max(LEVELS):
                    zs = tb.slerp(zA, zB, lam) if 0 < lam < 1 else z
                    put(f"lat_slerp_r{r}", lam, th.decode(zs, W["A"]), ref["B"], zs)
        print(f"lam {lam:.1f} done", flush=True)
    # the same latents as Experiment 12? (refinement on a GPU is not bit-reproducible)
    rep = {}
    for name, path, lam in () if max(LEVELS) != 100 else (("rt_A_r100", "lat_lerp_r100", 1.0), ("rt_B_r100", "lat_lerp_r100", 0.0),
                            ("lat_mean_r100", "lat_lerp_r100", 0.5), ("lat_slerp_r100", "lat_slerp_r100", 0.5),
                            ("lat_matched_mean_r100", "lat_matched_lerp_r100", 0.5)):
        a = tm.load(os.path.join(E12, "networks", "width_64", name + ".npz"))
        b = tm.load(os.path.join(OUT, path, f"lam_{lam:.1f}.npz"))
        rep[name] = {"max_abs_difference": float(max(np.abs(a[k] - b[k]).max() for k in tm.NAMES)),
                     "rel_sq_difference": tm.rel_error(b, a)["all"]}
    rec["reproduction_of_experiment_12"] = rep
    print("against Experiment 12's stored networks:", rep, flush=True)
    g.dump(rec, os.path.join(EXP, "ddpm", "networks.json"))


if __name__ == "__main__":
    main()

"""Experiment 15, GPT-2 part, Theta side: latents of the two TinyShakespeare parents of Theus et al.'s repository,
latent-space interpolation paths, their loss, and the midpoints for retraining.

For each refinement level r in LEVELS (updates of the latents toward the network's own weights; one trajectory):
  lat_lerp_r<r>        decode(lam * z_A + (1 - lam) * z_B)                      lam = 0, 0.1, ..., 1 (lam = 1 is A)
  lat_lerp_delta_r<r>  lam * A + (1 - lam) * B + [decode(z_lam) - lam * decode(z_A) - (1 - lam) * decode(z_B)]
                       the same path with exact endpoints: what the decoder adds to the straight line in weight space
  lat_slerp_r<r>       decode(token-wise spherical interpolation of z_A and z_B); only at the highest level
Records the test and validation loss of every point, its distance to the weight-space interpolation, and saves the
lam = 0.5 networks and the round trip of A (lam = 1) for the retraining test.

<theta env>/bin/python gpt2_theta.py        (GPU; about 4 hours for LEVELS up to 100)
"""
import os, sys, time
import torch
import gpt2_common as g
import theta_big as tb
from paths import CACHE, EXP

LEVELS = (0, 10, 100)
LAMS = [round(0.1 * i, 1) for i in range(11)]
LAPE = os.path.join(EXP, "lape", "gpt2_vectors.npz")
OUT = os.path.join(EXP, "gpt2", "curves_theta.json")
LOG = os.path.join(EXP, "gpt2", "theta_run.log")


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def point(sd, ref):
    return {"test": g.loss_of_state(sd, "test"), "validation": g.loss_of_state(sd, "validation"),
            "rel_sq_error_vs_weight_lerp": tb.rel_error(sd, ref)}


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    os.makedirs(os.path.join(CACHE, "gpt2_latents"), exist_ok=True)
    os.makedirs(os.path.dirname(LAPE), exist_ok=True)
    import theta, transformers
    sa, sb = g.parent_state("A"), g.parent_state("B")
    tb.build_lape(LAPE, {k: tuple(v.shape) for k, v in sa.items()})
    th = tb.ThetaBig(LAPE)
    log(f"{tb.THETA}@{tb.THETA_REVISION[:8]}, torch {torch.__version__}, transformers {transformers.__version__}, "
        f"{torch.cuda.get_device_name(0)}; {th.n_tokens(sa):,} tokens in {len(th.windows(sa)[0])} windows")
    res = {"lams": LAMS, "convention": "lam = weight of A (model_dir_0, seed 0); lam = 0 is B (seed 1)",
           "parents": {"A": {s: g.loss_of_state(sa, s) for s in ("test", "validation")},
                       "B": {s: g.loss_of_state(sb, s) for s in ("test", "validation")}},
           "paths": {}, "refinement_error": {}, "latents": {}}
    log(f"parents: {res['parents']}")
    R = {"A": th.refiner(sa), "B": th.refiner(sb)}
    for r in LEVELS:
        t0 = time.time()
        z = {}
        for p in ("A", "B"):
            z[p] = R[p].advance(r, log)
            torch.save(z[p].half(), os.path.join(CACHE, "gpt2_latents", f"{p}_r{r}.pt"))
            res["refinement_error"][p] = {str(k): v for k, v in R[p].trace.items()}
            log(f"  latents of {p} after {r} updates: relative squared error {R[p].trace[r]:.4g}, "
                f"RMS {float(z[p].pow(2).mean().sqrt()):.3f}")
        res["latents"][f"r{r}"] = {
            "rms_z_A": float(z["A"].pow(2).mean().sqrt()), "rms_z_B": float(z["B"].pow(2).mean().sqrt()),
            "cosine_z_A_z_B": float((z["A"] * z["B"]).sum() / (z["A"].norm() * z["B"].norm()))}
        dA, dB = th.decode(z["A"], sa), th.decode(z["B"], sa)
        kinds = ["lat_lerp", "lat_lerp_delta"] + (["lat_slerp"] if r == max(LEVELS) else [])
        for kind in kinds:
            res["paths"][f"{kind}_r{r}"] = {}
        for lam in LAMS:
            ref = g.lerp_state(sa, sb, lam)
            d = dA if lam == 1 else dB if lam == 0 else th.decode(lam * z["A"] + (1 - lam) * z["B"], sa)
            nets = {"lat_lerp": d,
                    "lat_lerp_delta": {k: ref[k] + d[k] - lam * dA[k] - (1 - lam) * dB[k] for k in ref}}
            if "lat_slerp" in kinds:
                nets["lat_slerp"] = d if lam in (0, 1) else th.decode(tb.slerp(z["A"], z["B"], lam), sa)
            for kind, sd in nets.items():
                res["paths"][f"{kind}_r{r}"][f"{lam:.1f}"] = point(sd, ref)
                if lam == 0.5:
                    g.save_state(sd, f"{kind}_r{r}_mid")
            if lam == 1:
                g.save_state(d, f"rt_A_r{r}")
            log(f"  r{r} lam {lam:.1f}: " + ", ".join(
                f"{kind} test {res['paths'][f'{kind}_r{r}'][f'{lam:.1f}']['test']:.4f}" for kind in nets))
            g.dump(res, OUT)
        log(f"level r{r} done in {time.time() - t0:.0f} s")
    log("done")


if __name__ == "__main__":
    main()

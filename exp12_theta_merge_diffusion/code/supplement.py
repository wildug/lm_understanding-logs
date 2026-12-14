"""Post-hoc supplement to Experiments 12 and 14 (written after the runs and after the independent review; not part
of the frozen method, and its networks are not the experiments' results).

The review found that the frozen method's choice to refine the zero network's latents z_0 hurts every lat_sum and
lat_stitch at 10 and 100 steps: z_0 already decodes to zero from the encoder, and Adam keeps moving it. This script
redoes those merges with the encoder's z_0 ("z0enc"), tries two other rules for the tokens both parents share, and,
where the parents sit side by side (H = 2h), adds an oracle that is not a merge of the parents' latents.

At refinement levels 0 and 100 (z_A, z_B refined as in the frozen method; z_0e = the encoder's latents of the
all-zero network, never refined):
  lat_sum_z0enc          decode(z_A + z_B - z_0e)
  lat_stitch_z0enc       z_A / z_B in the tokens only A / only B occupies, z_A + z_B - z_0e elsewhere        (H > h)
  lat_stitch_mean        ... 0.5 z_A + 0.5 z_B elsewhere                                                      (H > h)
  lat_stitch_slerp       ... the spherical midpoint elsewhere                                                 (H > h)
  oracle_rt_sum          decode(z_S), z_S = the (refined) latents of the weight-space sum P_A + P_B itself:
                         what Theta's round trip leaves of the side-by-side stack                             (H = 2h)
  oracle_stitch          z_A / z_B in the single-parent tokens, z_S elsewhere                                 (H = 2h)
  ..._masked             entries outside the padded parents' supports set to 0                                (H > h)
Also recorded: how closely the re-refined z_A, z_B reproduce the main run (largest difference of the decoded round
trip to networks/width_<H>/rt_A_r100.npz), and the refined latents themselves (float16, <latents dir>/width_<H>.npz).

python supplement.py <latents dir>     (in the experiment's code/ folder; conda env `theta`, one GPU)
writes ../supplement/networks/width_<H>/<name>.npz and ../supplement/networks/width_<H>.json
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.getcwd(), HERE]
import theta_merge as tm, lape   # noqa: F401  (before config, see run_theta.py)
import config

LEVELS = (0, 100)


def main(latent_dir):
    import torch
    th = tm.Theta(config.LAPE)
    P = config.parents()
    h = config.H_PARENT
    out_root = os.path.join(config.EXP, "supplement", "networks")
    os.makedirs(latent_dir, exist_ok=True)
    for H in config.WIDTHS:
        rec_path = os.path.join(out_root, f"width_{H}.json")
        if os.path.exists(rec_path):
            continue
        out = os.path.join(out_root, f"width_{H}")
        os.makedirs(out, exist_ok=True)
        PA, SA = tm.pad(P["A"], H, 0)
        PB, SB = tm.pad(P["B"], H, H - h)
        union = {k: SA[k] | SB[k] for k in tm.NAMES}
        w_sum = tm.combine((1, 1), PA, PB)
        zero = {k: np.zeros_like(PA[k]) for k in tm.NAMES}
        t0 = time.time()
        Z = {"A": th.refine(PA, LEVELS)[0], "B": th.refine(PB, LEVELS)[0]}
        if H == 2 * h:
            Z["S"] = th.refine(w_sum, LEVELS)[0]
        z0e = th.encode(zero)
        occ_A, occ_B = th.occupied(SA), th.occupied(SB)
        only_A, only_B = (occ_A & ~occ_B)[:, None], (occ_B & ~occ_A)[:, None]
        nets, rec = {}, {}
        for r in LEVELS:
            zA, zB = Z["A"][r], Z["B"][r]

            def stitch(shared):
                return torch.where(only_A, zA, torch.where(only_B, zB, shared))

            jobs = {"lat_sum_z0enc": zA + zB - z0e}
            if H > h:
                jobs.update({"lat_stitch_z0enc": stitch(zA + zB - z0e), "lat_stitch_mean": stitch(0.5 * zA + 0.5 * zB),
                             "lat_stitch_slerp": stitch(tm.slerp_mid(zA, zB))})
            if "S" in Z:
                jobs.update({"oracle_rt_sum": Z["S"][r], "oracle_stitch": stitch(Z["S"][r])})
            for n, z in jobs.items():
                W = th.decode(z, PA)
                variants = {f"{n}_r{r}": W}
                if H > h:
                    variants[f"{n}_masked_r{r}"] = {k: (W[k] * union[k]).astype(np.float32) for k in tm.NAMES}
                for name, V in variants.items():
                    nets[name] = V
                    rec[name] = {"method": n, "refine_steps": r, "masked": "_masked" in name, "counterpart": "w_sum",
                                 "width": H, "nonzero": tm.n_nonzero(V),
                                 "rel_sq_error_vs_counterpart": tm.rel_error(V, w_sum)}
        main_dir = os.path.join(config.EXP, "networks", f"width_{H}")
        rep = {}
        for p, PP in (("A", PA), ("B", PB)):
            W = th.decode(Z[p][LEVELS[-1]], PA)
            M = tm.load(os.path.join(main_dir, f"rt_{p}_r100.npz"))
            rep[p] = {"max_abs_difference_to_main_run_rt_r100": max(float(np.abs(W[k] - M[k]).max()) for k in tm.NAMES),
                      "rel_sq_error_to_parent": tm.rel_error(W, PP)["all"]}
        rec["_reproduction_of_main_run"] = rep
        for n, W in nets.items():
            tm.save(W, os.path.join(out, n + ".npz"))
        np.savez_compressed(os.path.join(latent_dir, f"width_{H}.npz"), z0_encoder=z0e.numpy().astype(np.float16),
                            **{f"z_{s}_r{r}": Z[s][r].numpy().astype(np.float16) for s in Z for r in LEVELS})
        json.dump(rec, open(rec_path, "w"), indent=1)
        print(f"H={H}: {len(nets)} networks, {time.time() - t0:.0f} s; reproduction {rep}", flush=True)
        for n, r in rec.items():
            if not n.startswith("_"):
                print(f"  {n}: relative squared error to w_sum {r['rel_sq_error_vs_counterpart']['all']:.4g}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

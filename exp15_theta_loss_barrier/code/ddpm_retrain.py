"""Experiment 15, diffusion part: how much training does an interpolated network need to draw both shapes?

Every start is trained on circles and squares together (ddpm_common.train: Adam, learning rate 1e-3, batch 512) for
40,000 steps, the length of the parents' own training, and evaluated at CHECKPOINTS: the held-out denoising loss and
Experiment 9's evaluation of 1,000 generated samples. "Steps needed" = the first checkpoint that is a success by
Experiment 9's criteria (circles >= 25 %, squares >= 25 %, together >= 80 %, no collapse) and stays one at every
later checkpoint. Three seeds per start.

Starts: scratch (a fresh network), parent_A and parent_B (one parent, which has to learn the other shape), and the
lam = 0.5 network of the interpolation paths. `validate` first trains a circle-only network from scratch with the
same recipe and compares it with the parent A.

<venvs>/sandbox_full/bin/python ddpm_retrain.py validate | run
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
import ddpm_common as dc
from ddpm_score import evaluate_net
from paths import EXP

STEPS = 40_000
CHECKPOINTS = (0, 30, 100, 300, 1_000, 3_000, 10_000, 20_000, 40_000)
SEEDS = (0, 1, 2)
MID = "lam_0.5.npz"
STARTS = {"scratch": None, "parent_A": "w_lerp/lam_1.0.npz", "parent_B": "w_lerp/lam_0.0.npz",
          "w_lerp_mid": "w_lerp/" + MID, "w_matched_lerp_mid": "w_matched_lerp/" + MID,
          "lat_lerp_r100_mid": "lat_lerp_r100/" + MID, "lat_slerp_r100_mid": "lat_slerp_r100/" + MID,
          "lat_matched_lerp_r100_mid": "lat_matched_lerp_r100/" + MID,
          "lat_lerp_delta_r100_mid": "lat_lerp_delta_r100/" + MID, "lat_lerp_r0_mid": "lat_lerp_r0/" + MID}
OUT = os.path.join(EXP, "ddpm", "retrain.json")


def one(job):
    start, seed = job
    W0 = None if STARTS[start] is None else dc.load_net(os.path.join(EXP, "ddpm", "networks", STARTS[start]))
    ck = dc.train(W0, STEPS, seed, CHECKPOINTS)
    curve = [{"step": s, **evaluate_net(ck[s])} for s in CHECKPOINTS]
    dc.save_net(ck[STEPS], os.path.join(EXP, "ddpm", "retrained", f"{start}_seed{seed}.npz"))
    ok = [c["outcome"] == "success" for c in curve]
    first = next((c["step"] for i, c in enumerate(curve) if all(ok[i:])), None)
    return start, seed, {"curve": curve, "steps_to_lasting_success": first,
                         "final_joint_loss": curve[-1]["loss"]["joint"]}


def validate():
    D = dc.data()
    W = dc.train(None, STEPS, 0, (STEPS,), shapes=("circle",))[STEPS]
    rec = {"circle_only_from_scratch": evaluate_net(W), "parent_A": evaluate_net(dc.parents()["A"])}
    json.dump(rec, open(os.path.join(EXP, "ddpm", "recipe_validation.json"), "w"), indent=1)
    for k, v in rec.items():
        print(k, "loss", {a: round(b, 4) for a, b in v["loss"].items()}, v["classified_as"], v["outcome"])


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"checkpoints": CHECKPOINTS, "runs": {}}
    jobs = [(s, seed) for s in STARTS for seed in SEEDS if f"{s}/seed{seed}" not in res["runs"]]
    with Pool(12) as pool:
        for start, seed, rec in pool.imap_unordered(one, jobs):
            res["runs"][f"{start}/seed{seed}"] = rec
            json.dump(res, open(OUT, "w"), indent=1)
            print(f"{start} seed {seed}: lasting success from step {rec['steps_to_lasting_success']}; " + " ".join(
                f"{c['step']}:{100 * c['classified_as']['circle']:.0f}/{100 * c['classified_as']['square']:.0f}"
                for c in rec["curve"]) + f"; final joint loss {rec['final_joint_loss']:.4f}", flush=True)


if __name__ == "__main__":
    validate() if sys.argv[1] == "validate" else main()

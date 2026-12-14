"""Regenerates the first samples of the Theta networks shown in figures/theta.pdf (Experiments 12 and 14 store their
samples only as text, because they follow from the network and the seed). Uses Experiment 9's evaluator unchanged
(1,000 samples, noise seed 424242) and refuses to save unless the class shares equal the stored eval records.

<venvs>/sandbox_full/bin/python figures/theta_samples.py      writes figures/data/theta_samples.npz
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "exp9_merge_diffusion", "code"))
import evaluate, task   # Experiment 9's

N_KEEP = 6
NETS = {  # key: (experiment dir, width dir, network name)
    "rt_A_w64": ("exp12_theta_merge_diffusion", "width_64", "rt_A_r100"),
    "rt_B_w64": ("exp12_theta_merge_diffusion", "width_64", "rt_B_r100"),
    "merge_w64": ("exp12_theta_merge_diffusion", "width_64", "lat_slerp_r100"),
    "merge_w112": ("exp14_theta_merge_diffusion_budget", "width_112", "lat_stitch_masked_r100"),
    "merge_w128": ("exp12_theta_merge_diffusion", "width_128", "lat_stitch_masked_r100"),
}


def one(item):
    key, (exp, width, name) = item
    ev, X, res = evaluate.score(task.load(os.path.join(ROOT, exp, "networks", width, name + ".npz")))
    stored = json.load(open(os.path.join(ROOT, exp, "eval", width, name + ".json")))["eval"]["classified_as"]
    same = all(abs(ev["classified_as"][k] - stored[k]) < 1e-12 for k in stored)
    return key, same, np.asarray(X[:N_KEEP], np.float32), np.asarray(res["label"][:N_KEEP])


if __name__ == "__main__":
    out = {}
    with Pool(len(NETS)) as pool:
        for key, same, X, lab in pool.imap(one, NETS.items()):
            print(key, "matches the stored eval record" if same else "DIFFERS from the stored eval record", flush=True)
            if not same:
                sys.exit(1)
            out[key + "__samples"], out[key + "__label"] = X, lab
    os.makedirs(os.path.join(ROOT, "figures", "data"), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, "figures", "data", "theta_samples.npz"), **out)
    print("wrote figures/data/theta_samples.npz")

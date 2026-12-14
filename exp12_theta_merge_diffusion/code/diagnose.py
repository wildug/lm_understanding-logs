"""Post-hoc diagnostics of Experiments 12-14 (written after the runs; reads the networks, changes no score).

For every network decoded by Theta, against the exact weight-space networks of the same width:
  norm_ratio            |W| / |counterpart|            (all tensors as one vector)
  cosine_counterpart    cosine(W, counterpart)          the counterpart is the same arithmetic done on the weights
  cosine_A, cosine_B    cosine(W, padded parent A), cosine(W, padded parent B)
  share_A, share_B      the squared norm of W inside A's (B's) support but outside the other's, as a share of |W|^2
                        (H > h only)
Diffusion experiments only (needs Experiment 9's sampler): distinct_images = the number of different 0/1 images
(pixels above 0) among the 1,000 samples of the evaluation seed; the parents draw 702 (A) and 483 (B).

python diagnose.py      (in the experiment's code/ folder) -> ../diagnostics.json
<venvs>/sandbox_full/bin/python for Experiments 12 and 14, any numpy for Experiment 13.
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd())
sys.path.insert(1, HERE)
import theta_merge as tm
import config


def vec(W, M=None):
    return np.concatenate([(W[k] if M is None else W[k] * M[k]).ravel() for k in tm.NAMES]).astype(np.float64)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def distinct(job):
    import evaluate   # Experiment 9's
    X = evaluate.generate(tm.load(job))
    return int(len(np.unique(X > 0, axis=0)))


def main():
    P = config.parents()
    h = config.H_PARENT
    out, jobs = {}, []
    for H in config.WIDTHS:
        d = os.path.join(config.EXP, "networks", f"width_{H}")
        gen = json.load(open(d + ".json"))
        _, SA = tm.pad(P["A"], H, 0)
        _, SB = tm.pad(P["B"], H, H - h)
        onlyA = {k: SA[k] & ~SB[k] for k in tm.NAMES}
        onlyB = {k: SB[k] & ~SA[k] for k in tm.NAMES}
        PA, PB = vec(tm.load(f"{d}/w_parent_A.npz")), vec(tm.load(f"{d}/w_parent_B.npz"))
        for n, g in gen.items():
            if n.startswith("_"):
                continue
            W = tm.load(f"{d}/{n}.npz")
            w = vec(W)
            r = {"cosine_A": cos(w, PA), "cosine_B": cos(w, PB)}
            if g["kind"] == "theta":
                c = vec(tm.load(f"{d}/{g['counterpart']}.npz"))
                r.update({"norm_ratio": float(np.linalg.norm(w) / np.linalg.norm(c)), "cosine_counterpart": cos(w, c)})
            if H > h:
                r.update({"share_A": float((vec(W, onlyA) ** 2).sum() / (w ** 2).sum()),
                          "share_B": float((vec(W, onlyB) ** 2).sum() / (w ** 2).sum())})
            out[f"width_{H}/{n}"] = r
            jobs.append((f"width_{H}/{n}", f"{d}/{n}.npz"))
    if config.SCORER == "diffusion":
        from multiprocessing import Pool
        with Pool(12) as pool:
            for (key, _), k in zip(jobs, pool.imap(distinct, [j[1] for j in jobs])):
                out[key]["distinct_images"] = k
    json.dump(out, open(os.path.join(config.EXP, "diagnostics.json"), "w"), indent=1)
    for k, r in out.items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})


if __name__ == "__main__":
    main()

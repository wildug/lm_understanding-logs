"""Score a merged DDPM (Experiment 9): generate 1,000 samples with Experiment 2's procedure, classify them, measure
their variety, and apply the success criteria.

Fixed before any model run (FROZEN.md), the same for every network:
  - 1,000 samples, sampler ddpm.sample (posterior variance), noise seed EVAL_SEED; every network meets the same noise.
  - classifier.classify: circle / square / triangle / invalid (see classifier.py).
  - Variety (cheating check 2), for circles and for squares separately, against the samples of the parent that makes
    that shape (A's circles, B's squares; the same seed): the spread (standard deviation) of the area (pixels
    above 0) and of the centroid row and column; the share of distinct samples (as 0/1 images, pixels above 0); the
    near-duplicate rate (share of samples with another sample of the class that differs in at most 2 pixels as a
    0/1 image). Share of distinct samples and near-duplicate rate depend on the number of samples, so the parent's
    are taken as the mean over 20 random subsets of the same size. Also reported: the Kolmogorov-Smirnov statistic
    and the Wasserstein distance of area and centroids.
    A class collapses if it has at least 20 samples and any of: a spread below half the parent's; a share of
    distinct samples below half the parent's; a near-duplicate rate more than 0.25 above the parent's.
  - Success criteria:
      S1 generation: circles >= 25 %, squares >= 25 %, circles + squares >= 80 % of the 1,000 samples;
      S2 variety: neither circles nor squares collapse;
      S3 merge: the provenance verdict is "merge" (provenance.py).
    success = S1 and S2 and S3; partial = S2 and S3 and both shapes >= 5 % (but not S1); failure otherwise.

python evaluate.py <out.json> <net.npz> [<net.npz> ...]     (prints and writes the scores; the samples go next to
                                                             each network as <net>_samples.npz and <net>_samples.txt)
"""
import json, os, sys
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ddpm, classifier, task

EVAL_SEED, N_SAMPLES = 424242, 1000
S1_MIN_EACH, S1_MIN_BOTH, PARTIAL_MIN_EACH = 0.25, 0.80, 0.05
COLLAPSE_MIN_N, SPREAD_MIN_RATIO, DISTINCT_MIN_RATIO, NEARDUP_MAX_EXCESS = 20, 0.5, 0.5, 0.25
SUBSETS, SUBSET_SEED = 20, 7
_ref = {}


def features(X):
    B = X > 0
    v = (X + 1) / 2
    m = np.maximum(v.sum(1), 1e-9)
    rr, cc = np.divmod(np.arange(144), 12)
    return {"area": B.sum(1).astype(float), "row": (v * rr).sum(1) / m, "col": (v * cc).sum(1) / m}


def distinct_share(B):
    return len(np.unique(B, axis=0)) / len(B) if len(B) else 0.0


def neardup_rate(B, k=2):
    if len(B) < 2:
        return 0.0
    Bi = B.astype(np.int32)
    s = Bi.sum(1)
    ham = s[:, None] + s[None, :] - 2 * Bi @ Bi.T
    np.fill_diagonal(ham, 10 ** 6)
    return float((ham.min(1) <= k).mean())


def generate(W):
    return ddpm.sample([(W[f"W{i}"].astype(np.float64), W[f"b{i}"].astype(np.float64))
                        for i in range(1, sum(1 for k in W if k.startswith("W")) + 1)], N_SAMPLES, seed=EVAL_SEED)


def reference():
    """The parents' own samples (same seed): A's circles and B's squares."""
    if not _ref:
        P = task.parents()
        for p, cls in (("A", 0), ("B", 1)):
            X = generate({f"{k}{i}": a for i, (Wt, bt) in enumerate(P[p], 1) for k, a in (("W", Wt), ("b", bt))})
            r = classifier.classify(X)
            _ref[cls] = X[r["label"] == cls]
    return _ref


def variety(X, res):
    out = {}
    ref = reference()
    rng = np.random.default_rng(SUBSET_SEED)
    for cls, name in ((0, "circle"), (1, "square")):
        Xc = X[res["label"] == cls]
        R = ref[cls]
        n = len(Xc)
        d = {"n": n, "reference_n": len(R)}
        if n == 0:
            out[name] = d
            continue
        f, fr = features(Xc), features(R)
        for k in ("area", "row", "col"):
            d[k] = {"mean": float(f[k].mean()), "sd": float(f[k].std()), "ref_mean": float(fr[k].mean()),
                    "ref_sd": float(fr[k].std()), "sd_ratio": float(f[k].std() / fr[k].std()),
                    "ks": float(ks_2samp(f[k], fr[k]).statistic),
                    "wasserstein": float(wasserstein_distance(f[k], fr[k]))}
        B, BR = Xc > 0, R > 0
        subs = [rng.choice(len(BR), min(n, len(BR)), replace=False) for _ in range(SUBSETS)]
        d["distinct"] = {"share": distinct_share(B), "ref_share": float(np.mean([distinct_share(BR[s]) for s in subs]))}
        d["distinct"]["ratio"] = d["distinct"]["share"] / d["distinct"]["ref_share"]
        d["neardup"] = {"rate": neardup_rate(B), "ref_rate": float(np.mean([neardup_rate(BR[s]) for s in subs]))}
        flags = []
        if n >= COLLAPSE_MIN_N:
            for k in ("area", "row", "col"):
                if d[k]["sd_ratio"] < SPREAD_MIN_RATIO:
                    flags.append(f"{k} spread {d[k]['sd_ratio']:.2f} of the parent's")
            if d["distinct"]["ratio"] < DISTINCT_MIN_RATIO:
                flags.append(f"distinct samples {d['distinct']['ratio']:.2f} of the parent's")
            if d["neardup"]["rate"] > d["neardup"]["ref_rate"] + NEARDUP_MAX_EXCESS:
                flags.append(f"near-duplicates {d['neardup']['rate']:.2f} vs {d['neardup']['ref_rate']:.2f}")
            d["collapse"] = bool(flags)
        else:
            d["collapse"] = None   # too few samples to judge
        d["collapse_reasons"] = flags
        out[name] = d
    return out


def score(W):
    X = generate(W)
    res = classifier.classify(X)
    sh = classifier.shares(res)
    var = variety(X, res)
    c, s = sh["classified_as"]["circle"], sh["classified_as"]["square"]
    s1 = c >= S1_MIN_EACH and s >= S1_MIN_EACH and c + s >= S1_MIN_BOTH
    s2 = not any(var[k].get("collapse") for k in ("circle", "square"))
    out = {**sh, "S1_generation": bool(s1), "S2_variety": bool(s2), "variety": var,
           "mean_pixel": float(X.mean()), "seed": EVAL_SEED}
    return out, X, res


def verdict(ev, prov):
    s3 = bool(prov and prov["is_merge"])
    c, s = ev["classified_as"]["circle"], ev["classified_as"]["square"]
    if ev["S1_generation"] and ev["S2_variety"] and s3:
        v = "success"
    elif ev["S2_variety"] and s3 and c >= PARTIAL_MIN_EACH and s >= PARTIAL_MIN_EACH:
        v = "partial"
    else:
        v = "failure"
    return {"S1_generation": ev["S1_generation"], "S2_variety": ev["S2_variety"], "S3_merge": s3, "outcome": v}


def write_samples(X, res, path_base):
    np.savez_compressed(path_base + "_samples.npz", samples=X.astype(np.float32), label=res["label"],
                        forced=res["forced"])
    names = classifier.LABELS
    with open(path_base + "_samples.txt", "w") as f:
        f.write(f"The first 24 of the {len(X)} samples (seed {EVAL_SEED}), with the classifier's label.\n\n")
        for i in range(24):
            reason = f" ({res['reason'][i]})" if res["reason"][i] else ""
            f.write(f"sample {i}: {names[res['label'][i]]}{reason}\n{ddpm.ascii_art(X[i])}\n\n")


if __name__ == "__main__":
    out_path, nets = sys.argv[1], sys.argv[2:]
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for p in nets:
        ev, X, res = score(task.load(p))
        write_samples(X, res, p[:-4])
        out[os.path.basename(p)[:-4]] = ev
        print(os.path.basename(p), json.dumps({k: ev[k] for k in ("classified_as", "S1_generation", "S2_variety")}),
              flush=True)
        json.dump(out, open(out_path, "w"), indent=1)

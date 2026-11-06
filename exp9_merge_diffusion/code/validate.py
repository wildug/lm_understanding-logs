"""Validation of the rebuilt sampler and the classifier against Experiment 2's records (VALIDATION.md).

For each of Experiment 2's three released models (circle d88aba69, square a6a9dfb7, triangle 246a5b58): 1,000
samples with the evaluation seed, classified; compared with ../../exp2_diffusion/eval/answer_key.json (quality:
classified_as, mean_pixel, frac_outside_range). Also: the CNN's accuracy on fresh synthetic shapes, and the same
sampling with the other usual DDPM variance (beta_t instead of the posterior variance).

python validate.py <out.json>
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ddpm, classifier, evaluate, shapes

KEY = os.path.join(HERE, "..", "..", "exp2_diffusion", "eval", "answer_key.json")


def main(out_path):
    key = json.load(open(KEY))
    out = {"seed": evaluate.EVAL_SEED, "n": evaluate.N_SAMPLES, "models": {}}
    for cls, pid in classifier.PARENTS.items():
        layers = ddpm.load(os.path.join(classifier.EXP2, pid + ".npz"))
        rec = key[pid]["quality"]
        row = {"shape": cls, "recorded": rec}
        for var in ("posterior", "beta"):
            X = ddpm.sample(layers, evaluate.N_SAMPLES, seed=evaluate.EVAL_SEED, variance=var)
            r = classifier.classify(X)
            sh = classifier.shares(r)
            k = shapes.CLASSES.index(cls)
            fc = sh["forced_choice"][cls]
            row[var] = {**sh, "mean_pixel": float(X.mean()), "mean_pixel_se": float(X.mean(1).std() / np.sqrt(len(X))),
                        "frac_outside_range": float(((X < -1) | (X > 1)).mean())}
            se = np.sqrt(fc * (1 - fc) / len(X) + rec["intended"] * (1 - rec["intended"]) / 1000)
            row[var]["forced_intended_minus_recorded"] = fc - rec["intended"]
            row[var]["z"] = (fc - rec["intended"]) / se if se > 0 else None
            if var == "posterior":
                # the samples on which the forced choice is not the model's own shape, and the invalid ones
                bad = np.where(r["forced"] != k)[0]
                row["not_own_shape_forced"] = [{"i": int(i), "forced": shapes.CLASSES[r["forced"][i]],
                                                "label": classifier.LABELS[r["label"][i]], "reason": r["reason"][i],
                                                "pixels_above_0": int(r["n_on"][i]), "max": float(X[i].max()),
                                                "art": ddpm.ascii_art(X[i])} for i in bad]
                inv = np.where(r["label"] == 3)[0]
                row["invalid_examples"] = [{"i": int(i), "reason": r["reason"][i], "forced": shapes.CLASSES[r["forced"][i]],
                                            "dist": float(r["dist"][i, r["forced"][i]]), "max": float(X[i].max()),
                                            "art": ddpm.ascii_art(X[i])} for i in inv[:6]]
        out["models"][pid] = row
        print(pid, cls, "forced", row["posterior"]["forced_choice"], "full", row["posterior"]["classified_as"],
              "recorded", rec["classified_as"], flush=True)
    rng = np.random.default_rng(999)
    Xs, ys = shapes.random_batch(2000, rng)
    out["cnn_synthetic_accuracy"] = float((classifier.cnn_probs(Xs).argmax(1) == ys).mean())
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])

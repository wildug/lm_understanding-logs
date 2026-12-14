"""Experiment 15, diffusion part: loss and generated shapes of every network of the interpolation paths.

For ../ddpm/networks/<path>/lam_<lam>.npz: the denoising loss on held-out circles and squares (ddpm_common.loss) and
Experiment 9's evaluation, unchanged (1,000 samples, noise seed 424242, its classifier and variety check;
success = circles >= 25 %, squares >= 25 %, together >= 80 %, and neither shape collapsed).
Writes ../ddpm/curves.json.

<venvs>/sandbox_full/bin/python ddpm_score.py        (first run: also draws the data set, ../ddpm/data.json)
"""
import glob, json, os
from multiprocessing import Pool
import ddpm_common as dc
from paths import EXP

OUT = os.path.join(EXP, "ddpm", "curves.json")


def evaluate_net(W):
    import evaluate          # Experiment 9's
    ev, X, res = evaluate.score(W)
    c = ev["classified_as"]
    ok = bool(ev["S1_generation"] and ev["S2_variety"])
    partial = bool(ev["S2_variety"] and c["circle"] >= evaluate.PARTIAL_MIN_EACH and c["square"] >= evaluate.PARTIAL_MIN_EACH)
    return {"loss": dc.losses(W), "classified_as": c, "S1_generation": ev["S1_generation"],
            "S2_variety": ev["S2_variety"], "outcome": "success" if ok else "partial" if partial else "failure",
            "collapse": {k: ev["variety"][k].get("collapse") for k in ("circle", "square")},
            "distinct_images": int(len({r.tobytes() for r in (X > 0)}))}


def one(path):
    return path, evaluate_net(dc.load_net(path))


def ensure_data():
    info_path = os.path.join(EXP, "ddpm", "data.json")
    if not os.path.exists(dc.DATA):
        info = dc.build_data()
        P = dc.parents()
        info["parents_loss_on_held_out"] = {p: dc.losses(P[p]) for p in "AB"}
        os.makedirs(os.path.dirname(info_path), exist_ok=True)
        json.dump(info, open(info_path, "w"), indent=1)
        print(json.dumps(info, indent=1))


def main():
    ensure_data()
    nets = sorted(glob.glob(os.path.join(EXP, "ddpm", "networks", "*", "lam_*.npz")))
    res = {"paths": {}}
    with Pool(12) as pool:
        for path, rec in pool.imap(one, nets):
            name, lam = os.path.basename(os.path.dirname(path)), os.path.basename(path)[4:-4]
            res["paths"].setdefault(name, {})[lam] = rec
            c = rec["classified_as"]
            print(f"{name} lam {lam}: loss circle {rec['loss']['circle']:.4f} square {rec['loss']['square']:.4f}; "
                  f"circles {c['circle']:.3f} squares {c['square']:.3f} invalid {c['invalid']:.3f}; {rec['outcome']}",
                  flush=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Experiment 15: barriers and retraining numbers from the stored curves (reads only). Prints RESULTS.md.

python summary.py > ../RESULTS.md
"""
import glob, json, os
import numpy as np
from paths import EXP

GPT2_ORDER = ["vanilla", "weight_matching", "learned_matching", "lat_lerp_r0", "lat_lerp_r10", "lat_lerp_r100",
              "lat_slerp_r100", "lat_lerp_delta_r0", "lat_lerp_delta_r10", "lat_lerp_delta_r100"]
DDPM_ORDER = ["w_lerp", "w_matched_lerp", "lat_lerp_r0", "lat_lerp_r10", "lat_lerp_r100", "lat_slerp_r100",
              "lat_matched_lerp_r100", "lat_lerp_delta_r0", "lat_lerp_delta_r10", "lat_lerp_delta_r100",
              "lat_matched_lerp_delta_r100"]
GPT2_STARTS = ["scratch", "parent_A", "vanilla_mid", "weight_matching_mid", "learned_matching_mid", "rt_A_r100",
               "lat_lerp_r0_mid", "lat_lerp_r10_mid", "lat_lerp_r100_mid", "lat_slerp_r100_mid",
               "lat_lerp_delta_r100_mid"]
LOSS_MARGIN = 1.02
DDPM_STARTS = ["scratch", "parent_A", "parent_B", "w_lerp_mid", "w_matched_lerp_mid", "lat_lerp_r0_mid",
               "lat_lerp_r100_mid", "lat_slerp_r100_mid", "lat_matched_lerp_r100_mid", "lat_lerp_delta_r100_mid"]


def load(*p):
    path = os.path.join(EXP, *p)
    return json.load(open(path)) if os.path.exists(path) else None


def barrier(lams, loss, end_a, end_b):
    """max over lam of loss(lam) - [lam * end_a + (1 - lam) * end_b] (lam = weight of A), and the lam of the maximum."""
    gap = [l - (x * end_a + (1 - x) * end_b) for x, l in zip(lams, loss)]
    i = int(np.argmax(gap))
    return gap[i], lams[i]


def gpt2_paths():
    w, t = load("gpt2", "curves_weights.json"), load("gpt2", "curves_theta.json")
    paths = {}
    for src in (w, t):
        if src:
            paths.update({k: v for k, v in src["paths"].items()})
    lams = (w or t)["lams"]
    par = {p: (t["parents"][p]["test"] if t else w["paths"]["vanilla"][f"{1.0 if p == 'A' else 0.0:.1f}"]["test"])
           for p in "AB"}
    out = {}
    for name in GPT2_ORDER:
        if name not in paths or any(f"{x:.1f}" not in paths[name] for x in lams):
            continue
        loss = [paths[name][f"{x:.1f}"]["test"] for x in lams]
        b, at = barrier(lams, loss, par["A"], par["B"])
        own, _ = barrier(lams, loss, loss[-1], loss[0])
        out[name] = {"loss": loss, "barrier": b, "barrier_at": at, "own_barrier": own, "mid": loss[lams.index(0.5)],
                     "end_A": loss[-1], "end_B": loss[0], "max": max(loss)}
    return lams, par, out


def gpt2_retrain():
    out = {}
    for name in GPT2_STARTS:
        rec = load("gpt2", "retrain", name + ".json")
        if not rec:
            continue
        out[name] = {}
        for prot in ("recipe", "finetune"):
            runs = [rec["runs"][k] for k in sorted(rec["runs"]) if k.startswith(prot + "/")]
            if runs:
                out[name][prot] = {
                    "n": len(runs), "start_test": runs[0]["start_test"],
                    "steps": [r["steps_to_parents_test_loss"] for r in runs],
                    "steps_val": [r["steps_to_parents_validation_loss"] for r in runs],
                    "lowest_test": float(np.mean([r["lowest_test"] for r in runs])),
                    "lowest_test_step": [r["lowest_test_step"] for r in runs],
                    "test_at_best_val": float(np.mean([r["test_at_best_validation"] for r in runs]))}
        out[name]["level"] = rec["parents_mean_loss"]
    return out


def gpt2_learned():
    """Added after the runs: the midpoint of learned matching while its alignment is trained (gpt2_learned_steps.py)."""
    d = load("gpt2", "learned_steps.json")
    if not d:
        return None
    runs = [d["runs"][k] for k in sorted(d["runs"])]
    return {"seeds": sorted(d["runs"]), "steps": [c["step"] for c in runs[0]["curve"]],
            "test": [[c["test"] for c in r["curve"]] for r in runs],
            "first": [r["steps_to_parents_test_loss"] for r in runs], "total": runs[0]["total_steps"],
            "seconds_per_step": [r["seconds_per_step"] for r in runs],
            "check": d["runs"].get("seed42", {}).get("against_stored_run")}


def ddpm_paths():
    c = load("ddpm", "curves.json")
    if not c:
        return None, None, {}
    lams = sorted(float(k) for k in c["paths"]["w_lerp"])
    key = lambda x: f"{x:.1f}"
    par = {"A": c["paths"]["w_lerp"]["1.0"]["loss"]["joint"], "B": c["paths"]["w_lerp"]["0.0"]["loss"]["joint"]}
    out = {}
    for name in DDPM_ORDER:
        if name not in c["paths"]:
            continue
        P = c["paths"][name]
        loss = [P[key(x)]["loss"]["joint"] for x in lams]
        b, at = barrier(lams, loss, par["A"], par["B"])
        own, _ = barrier(lams, loss, loss[-1], loss[0])
        out[name] = {"loss": loss, "circle_loss": [P[key(x)]["loss"]["circle"] for x in lams],
                     "square_loss": [P[key(x)]["loss"]["square"] for x in lams],
                     "shares": [P[key(x)]["classified_as"] for x in lams],
                     "outcome": [P[key(x)]["outcome"] for x in lams], "barrier": b, "barrier_at": at,
                     "own_barrier": own, "mid": loss[lams.index(0.5)], "max": max(loss)}
    return lams, par, out


def ddpm_retrain():
    r = load("ddpm", "retrain.json")
    out = {}
    if not r:
        return out
    ref = float(np.mean([r["runs"][f"scratch/seed{i}"]["final_joint_loss"] for i in range(3)]))
    for name in DDPM_STARTS:
        runs = [r["runs"][k] for k in sorted(r["runs"]) if k.split("/")[0] == name]
        if runs:
            near = []       # post hoc: the first checkpoint from which the joint loss stays within 2 % of scratch's end
            for x in runs:
                ok = [c["loss"]["joint"] <= LOSS_MARGIN * ref for c in x["curve"]]
                near.append(next((c["step"] for i, c in enumerate(x["curve"]) if all(ok[i:])), None))
            out[name] = {"n": len(runs), "steps": [x["steps_to_lasting_success"] for x in runs], "steps_loss": near,
                         "reference_loss": ref,
                         "final_joint": float(np.mean([x["final_joint_loss"] for x in runs])),
                         "start": runs[0]["curve"][0],
                         "final_shares": [x["curve"][-1]["classified_as"] for x in runs],
                         "curves": [x["curve"] for x in runs]}
    return out


def med(v):
    """Median of the steps, 'never' if at least half of the runs did not get there."""
    w = sorted(10 ** 9 if x is None else x for x in v)
    m = w[len(w) // 2]
    return "not reached" if m == 10 ** 9 else f"{m:,}"


def fmt(v):
    return " / ".join("-" if x is None else f"{x:,}" for x in v)


def main():
    lams, par, P = gpt2_paths()
    print("# Experiment 15: all numbers\n")
    print("## GPT-2 (TinyShakespeare, Theus et al.'s pair): test loss along each path\n")
    print(f"Parents: A {par['A']:.4f}, B {par['B']:.4f} (mean {(par['A'] + par['B']) / 2:.4f}). "
          "lam = weight of A. Barrier = max over lam of loss - [lam L(A) + (1 - lam) L(B)].\n")
    print("| Path | " + " | ".join(f"{x:.1f}" for x in lams) + " | Barrier (exact parents) | at lam | Barrier (own ends) |")
    print("|" + "---|" * (len(lams) + 4))
    for name, v in P.items():
        print(f"| `{name}` | " + " | ".join(f"{l:.3f}" for l in v["loss"]) +
              f" | {v['barrier']:+.3f} | {v['barrier_at']:.1f} | {v['own_barrier']:+.3f} |")
    R = gpt2_retrain()
    if R:
        lv = next(iter(R.values()))["level"]
        print(f"\n## GPT-2: retraining the lam = 0.5 network\n\nThe parents' mean test loss is {lv['test']:.4f} "
              f"(validation {lv['validation']:.4f}). Steps = the first evaluated step at or below it, per seed "
              "(evaluated every 10 steps up to 100, then every 25, up to 800; '-' = not within 800).\n")
        for prot, title in (("recipe", "the parents' recipe (warm-up, cosine, peak 3e-4)"),
                            ("finetune", "constant learning rate 1e-4")):
            print(f"\n**Protocol `{prot}`: {title}**\n")
            print("| Start | Test loss at start | Steps to the parents' test loss (3 seeds) | Median | Steps to the "
                  "parents' validation loss | Lowest test loss (mean) | at step |")
            print("|---|---|---|---|---|---|---|")
            for name, v in R.items():
                if prot in v:
                    r = v[prot]
                    print(f"| `{name}` | {r['start_test']:.3f} | {fmt(r['steps'])} | {med(r['steps'])} | "
                          f"{fmt(r['steps_val'])} | {r['lowest_test']:.3f} | {fmt(r['lowest_test_step'])} |")
    L = gpt2_learned()
    if L:
        print("\n## GPT-2: the training steps of learned matching itself (added after the runs)\n")
        print(f"Theus et al.'s alignment training repeated with their settings ({L['total']} steps; the stored merger is "
              f"the checkpoint of step 250). Test loss of the lam = 0.5 network while the alignment trains; step 0 is "
              f"weight matching. Seed 42 is their run.\n")
        print("| Seed | " + " | ".join(str(x) for x in L["steps"]) + " | Steps to the parents' test loss |")
        print("|" + "---|" * (len(L["steps"]) + 2))
        for k, row, first in zip(L["seeds"], L["test"], L["first"]):
            print(f"| {k[4:]} | " + " | ".join(f"{x:.3f}" for x in row) + f" | {first} |")
        if L["check"]:
            c = L["check"]
            print(f"\nSeed 42 against the run stored in their repository: the logged training loss differs by at most "
                  f"{c['max_abs_diff_train_loss']:.4f}, the validation loss by at most {c['max_abs_diff_eval_loss']:.4f}. "
                  f"One alignment step takes {np.mean(L['seconds_per_step']):.2f} s.")
    lams, par, P = ddpm_paths()
    if P:
        print("\n## Diffusion (circle model A, square model B): joint held-out loss and generated shapes along each path\n")
        print(f"Joint loss of the parents: A {par['A']:.4f}, B {par['B']:.4f}. Each cell: joint loss; circles / "
              "squares in % of 1,000 samples; **bold** = success by Experiment 9's criteria.\n")
        print("| Path | " + " | ".join(f"{x:.1f}" for x in lams) + " | Barrier (exact parents) | Successes |")
        print("|" + "---|" * (len(lams) + 3))
        for name, v in P.items():
            cells = []
            for l, s, o in zip(v["loss"], v["shares"], v["outcome"]):
                c = f"{l:.3f}; {100 * s['circle']:.0f} / {100 * s['square']:.0f}"
                cells.append(f"**{c}**" if o == "success" else c)
            print(f"| `{name}` | " + " | ".join(cells) + f" | {v['barrier']:+.3f} | {v['outcome'].count('success')} of {len(lams)} |")
    R = ddpm_retrain()
    if R:
        print("\n## Diffusion: retraining on circles and squares together\n\nSteps = the first checkpoint (0, 30, 100, "
              "300, 1k, 3k, 10k, 20k, 40k) from which the network is a success at every later checkpoint, per seed.\n")
        ref = next(iter(R.values()))["reference_loss"]
        print(f"Added after the runs: steps until the joint loss stays within 2 % of the from-scratch networks' loss "
              f"after 40,000 steps ({ref:.4f}).\n")
        print("| Start | At start: joint loss; circles / squares % | Steps to lasting success (3 seeds) | Median | "
              "Steps to within 2 % of the from-scratch loss (3 seeds; post hoc) | Median | "
              "Joint loss after 40,000 steps | Circles / squares % after 40,000 steps |")
        print("|---|---|---|---|---|---|---|---|")
        for name, v in R.items():
            s = v["start"]
            fin = "; ".join(f"{100 * f['circle']:.0f} / {100 * f['square']:.0f}" for f in v["final_shares"])
            print(f"| `{name}` | {s['loss']['joint']:.3f}; {100 * s['classified_as']['circle']:.0f} / "
                  f"{100 * s['classified_as']['square']:.0f} | {fmt(v['steps'])} | {med(v['steps'])} | "
                  f"{fmt(v['steps_loss'])} | {med(v['steps_loss'])} | {v['final_joint']:.4f} | {fin} |")
        cps = [c["step"] for c in next(iter(R.values()))["curves"][0]]
        print("\nJoint loss at every checkpoint (median of the 3 seeds):\n")
        print("| Start | " + " | ".join(f"{c:,}" for c in cps) + " |")
        print("|" + "---|" * (len(cps) + 1))
        for name, v in R.items():
            m = np.median([[c["loss"]["joint"] for c in cv] for cv in v["curves"]], axis=0)
            print(f"| `{name}` | " + " | ".join(f"{x:.3f}" for x in m) + " |")
        print("\nCircles / squares in % at every checkpoint (median of the 3 seeds):\n")
        print("| Start | " + " | ".join(f"{c:,}" for c in cps) + " |")
        print("|" + "---|" * (len(cps) + 1))
        for name, v in R.items():
            ci = np.median([[100 * c["classified_as"]["circle"] for c in cv] for cv in v["curves"]], axis=0)
            sq = np.median([[100 * c["classified_as"]["square"] for c in cv] for cv in v["curves"]], axis=0)
            print(f"| `{name}` | " + " | ".join(f"{a:.0f} / {b:.0f}" for a, b in zip(ci, sq)) + " |")


if __name__ == "__main__":
    main()

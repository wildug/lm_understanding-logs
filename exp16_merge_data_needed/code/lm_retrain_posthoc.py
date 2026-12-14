"""Experiment 16, added after the runs (not part of the frozen plan): the cross-corpus starts under a third
schedule, constant 3e-4 without warm-up. Under the frozen `recipe` schedule the three weight-space midpoints all
needed the same 225 steps, 120 of which are warm-up; this run asks whether the warm-up hides a difference.
Everything else as in lm_retrain.py. Records go to lm/cross/retrain_posthoc/.

<glmc env>/bin/python lm_retrain_posthoc.py [start ...]
"""
import json, os, sys, time
import lm, lm_retrain as R
from cfg import EXP, LM_SETTINGS

SETTING, NAME = "cross", "constant_3e-4"
R.PROTOCOLS[SETTING] = {NAME: {"lr": 3e-4, "warmup": 0, "total": None}}
STARTS = ["scratch", "parent_A", "parent_B", "vanilla_mid", "weight_matching_mid", "learned_matching_mid",
          "theta_r0_mid", "theta_r100_mid"]


def main():
    out_dir = os.path.join(EXP, "lm", SETTING, "retrain_posthoc")
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(EXP, "lm", SETTING, "retrain_posthoc.log"), "a")
    s = LM_SETTINGS[SETTING]
    par = {w: lm.losses(lm.model_from(lm.parent_state(s[w])), SETTING) for w in "AB"}
    levels = {d: min(par[w]["test"][d] for w in "AB") for d in s["data"]}
    for start in sys.argv[1:] or STARTS:
        path = os.path.join(out_dir, start + ".json")
        rec = json.load(open(path)) if os.path.exists(path) else {
            "setting": SETTING, "start": start, "parents": par, "levels_no_margin": levels,
            "protocols": R.PROTOCOLS[SETTING], "budget": R.BUDGET[SETTING], "runs": {}}
        for seed in R.SEEDS:
            key = f"{NAME}/seed{seed}"
            if key in rec["runs"]:
                continue
            t0 = time.time()
            r = rec["runs"][key] = R.run(SETTING, start, NAME, seed, levels)
            lm.dump(rec, path)
            c = r["curve"]
            msg = (f"{start} {key}: start " + "/".join(f"{c[0]['test'][d]:.3f}" for d in s["data"]) +
                   f", parents' level (no margin) after {r['reached_parents_at']} steps, ended at {r['ended_at']}, lowest "
                   + "/".join(f"{min(x['test'][d] for x in c):.3f}" for d in s["data"]) + f", {time.time() - t0:.0f} s")
            print(msg, flush=True)
            logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
            logf.flush()


if __name__ == "__main__":
    main()

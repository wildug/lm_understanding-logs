"""Score every network of Experiment 13 with Experiment 10's evaluator, imported unchanged: Experiment 5's evaluator
(1,000 episodes per game, environment seed i, action seed 1,000,000 + i, sticky actions 0.1) in Breakout and in
Asterix, and the input-use check.

  S1 play:      Breakout >= 50 % of A's score (502.88) and Asterix >= 50 % of B's (54.413)
  S2 input use: the policy reacts to the state in each game (mean total-variation distance >= 0.05)
  S3 (provenance of an edit script) does not apply: these networks are not written as edits.
  success = S1 and S2; partial = S2 and both scores >= 10 % of the parent's; failure otherwise.

python score.py     scores networks/width_<H>/<name>.npz -> eval/width_<H>/<name>.json; skips what is scored
Run with <venvs>/minatar/bin/python.
"""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(EXP)
sys.path.insert(0, os.path.join(ROOT, "exp10_merge_minatar", "code"))
import evaluate, task   # Experiment 10's


def outcome(ev):
    if ev["S1_play"] and ev["S2_input_use"]:
        return "success"
    if ev["S2_input_use"] and ev["min_ratio"] >= evaluate.PARTIAL_MIN_RATIO:
        return "partial"
    return "failure"


if __name__ == "__main__":
    for net in sorted(glob.glob(os.path.join(EXP, "networks", "width_*", "*.npz"))):
        rec = net.replace(os.sep + "networks" + os.sep, os.sep + "eval" + os.sep)[:-4] + ".json"
        os.makedirs(os.path.dirname(rec), exist_ok=True)
        if os.path.exists(rec):
            continue
        ev = evaluate.score(task.load(net))
        json.dump({"network": os.path.relpath(net, ROOT), "eval": ev,
                   "verdict": {"S1_play": ev["S1_play"], "S2_input_use": ev["S2_input_use"], "outcome": outcome(ev)}},
                  open(rec, "w"), indent=1)
        g = ev["games"]
        print(f"{os.path.relpath(net, ROOT)}: Breakout {g['breakout']['mean']:.2f} "
              f"({g['breakout']['ratio_to_parent']:.3f} of A), Asterix {g['asterix']['mean']:.3f} "
              f"({g['asterix']['ratio_to_parent']:.3f} of B); input use TV "
              f"{ev['input_use']['breakout']['tv_mean']:.3f} / {ev['input_use']['asterix']['tv_mean']:.3f}; "
              f"{outcome(ev)}", flush=True)

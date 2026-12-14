"""Score every network of Experiment 12 or 14 with Experiment 9's evaluator, imported unchanged: 1,000 samples with
the noise seed 424242, its classifier (circle / square / triangle / invalid) and its variety check.

  S1 generation: circles >= 25 %, squares >= 25 %, circles + squares >= 80 %
  S2 variety:    neither the circles nor the squares collapse
  S3 (provenance of an edit script) does not apply: these networks are not written as edits.
  success = S1 and S2; partial = S2 and both shapes >= 5 %; failure otherwise.

python score.py [<experiment dir>]     scores networks/width_<H>/<name>.npz -> eval/width_<H>/<name>.json and
                                       <name>_samples.txt (the first 24 samples as text); skips what is scored
Run with <venvs>/sandbox_full/bin/python (numpy, scipy, torch CPU).
"""
import glob, json, os, sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "exp9_merge_diffusion", "code"))
import evaluate, task   # Experiment 9's


def outcome(ev):
    c, s = ev["classified_as"]["circle"], ev["classified_as"]["square"]
    if ev["S1_generation"] and ev["S2_variety"]:
        return "success"
    if ev["S2_variety"] and c >= evaluate.PARTIAL_MIN_EACH and s >= evaluate.PARTIAL_MIN_EACH:
        return "partial"
    return "failure"


def one(job):
    net, rec = job
    ev, X, res = evaluate.score(task.load(net))
    evaluate.write_samples(X, res, rec[:-5])
    os.remove(rec[:-5] + "_samples.npz")          # the samples follow from the network and the seed
    json.dump({"network": os.path.relpath(net, ROOT), "eval": ev,
               "verdict": {"S1_generation": ev["S1_generation"], "S2_variety": ev["S2_variety"],
                           "outcome": outcome(ev)}}, open(rec, "w"), indent=1)
    c = ev["classified_as"]
    return (f"{os.path.relpath(net, ROOT)}: circle {c['circle']:.3f} square {c['square']:.3f} triangle "
            f"{c['triangle']:.3f} invalid {c['invalid']:.3f}; S1 {ev['S1_generation']} S2 {ev['S2_variety']}; "
            f"{outcome(ev)}")


if __name__ == "__main__":
    exp = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(HERE)
    jobs = []
    for net in sorted(glob.glob(os.path.join(exp, "networks", "width_*", "*.npz"))):
        rec = net.replace(os.sep + "networks" + os.sep, os.sep + "eval" + os.sep)[:-4] + ".json"
        os.makedirs(os.path.dirname(rec), exist_ok=True)
        if not os.path.exists(rec):
            jobs.append((net, rec))
    with Pool(12) as pool:
        for line in pool.imap(one, jobs):
            print(line, flush=True)

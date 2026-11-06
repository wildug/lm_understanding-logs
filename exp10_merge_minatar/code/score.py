"""Score one reply or baseline script of Experiment 10 end to end: read the last edits block (edits.py), keep the
network, check provenance (provenance.py), play 1,000 episodes of each game and check input use (evaluate.py), and
apply the success criteria (evaluate.verdict).

python score.py <variant> <reply.md or script.edits> <network.npz> <record.json>
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edits, provenance, task, evaluate

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def rel(p):
    return os.path.relpath(os.path.abspath(p), ROOT)


def score(variant, text_path, net_path, rec_path):
    spec = task.spec(variant)
    W, hidden, rep, prov = edits.apply(open(text_path).read(), spec)
    task.save(W, net_path)
    pr = provenance.report(W, hidden, prov, spec)
    ev = evaluate.score(task.load(net_path))
    rec = {"variant": variant, "source": rel(text_path), "network": rel(net_path),
           "read": {**rep, "errors_n": len(rep["errors"]), **edits.summary(W)},
           "provenance": pr, "eval": ev, "verdict": evaluate.verdict(ev, pr)}
    json.dump(rec, open(rec_path, "w"), indent=1)
    g = ev["games"]
    print(f"{rel(text_path)} [{variant}]: hidden {hidden}, {rep['applied']} statements applied, "
          f"{len(rep['errors'])} errors, rejected {rep['rejected']}; Breakout {g['breakout']['mean']:.1f} "
          f"({g['breakout']['ratio_to_parent']:.2f} of A), Asterix {g['asterix']['mean']:.2f} "
          f"({g['asterix']['ratio_to_parent']:.2f} of B); input use TV {ev['input_use']['breakout']['tv_mean']:.3f} / "
          f"{ev['input_use']['asterix']['tv_mean']:.3f}; provenance: {pr['verdict']} (copied {pr['copied_share']:.3f}); "
          f"outcome {rec['verdict']['outcome']}", flush=True)
    return rec


if __name__ == "__main__":
    score(*sys.argv[1:5])

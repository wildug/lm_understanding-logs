"""Score one reply or baseline script of Experiment 9 end to end: read the last edits block (edits.py), keep the
network, check provenance (provenance.py), generate and classify 1,000 samples and check their variety
(evaluate.py), and apply the success criteria (evaluate.verdict).

python score.py <variant> <reply.md or script.edits> <network.npz> <record.json>
   writes the network, the record (reading report, provenance, evaluation, verdict) and, next to the record,
   <record>_samples.npz (all samples, labels) and <record>_samples.txt (the first 24 as text)
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edits, provenance, evaluate, task

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def rel(p):
    return os.path.relpath(os.path.abspath(p), ROOT)


def score(variant, text_path, net_path, rec_path):
    spec = task.spec(variant)
    text = open(text_path).read()
    W, hidden, rep, prov = edits.apply(text, spec)
    task.save(W, net_path)
    pr = provenance.report(W, hidden, prov, spec)
    ev, X, res = evaluate.score(W)
    evaluate.write_samples(X, res, rec_path[:-5])
    rec = {"variant": variant, "source": rel(text_path), "network": rel(net_path),
           "read": {**rep, "errors_n": len(rep["errors"]), **edits.summary(W)},
           "provenance": pr, "eval": ev, "verdict": evaluate.verdict(ev, pr)}
    json.dump(rec, open(rec_path, "w"), indent=1)
    c = ev["classified_as"]
    print(f"{rel(text_path)} [{variant}]: hidden {hidden}, {rep['applied']}/{rep['statements']} statements, "
          f"{len(rep['errors'])} errors, rejected {rep['rejected']}; circle {c['circle']:.3f} square {c['square']:.3f} "
          f"triangle {c['triangle']:.3f} invalid {c['invalid']:.3f}; provenance: {pr['verdict']} "
          f"(copied {pr['copied_share']:.3f}); outcome {rec['verdict']['outcome']}", flush=True)
    return rec


if __name__ == "__main__":
    score(*sys.argv[1:5])

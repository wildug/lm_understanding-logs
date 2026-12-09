"""Experiment 11: Experiment 9's merge (circle model A + square model B -> one network that draws both) in a network
too small to hold A and B side by side.

The merged network is 160 -> H -> H -> 144 with ReLU, H = 80, 96 or 112 (1.25, 1.5 and 1.75 times the parents'
H = 64). A and B side by side need H = 128: all 64 + 64 first-layer units of the two parents are active while they
generate (and 60 + 58 second-layer units), so every width here forces the merged network to share or drop units.
Experiment 9 gave the two ends: H = 64 (fixed_size, failed) and free shape with twice the parameters (succeeded by
putting A and B side by side, 132 and 131 units, with a switch).

Everything else is Experiment 9's, imported unchanged from ../../exp9_merge_diffusion/code/: the parents, the prompt
text (only the merged network's size differs from its fixed_size prompt), the edit language and its reader
(edits.py), the provenance check (provenance.py), the sampler (ddpm.py), the classifier, the variety check and the
success criteria (evaluate.py).

python budget.py prompts                                        writes <variant>/prompt.txt
python budget.py score <variant> <reply.md> <net.npz> <rec.json>  scores one reply (as Experiment 9's score.py)
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(EXP)
EXP9 = os.path.join(ROOT, "exp9_merge_diffusion", "code")
sys.path.insert(0, EXP9)
import task, edits, provenance, evaluate, build_prompts   # Experiment 9's modules

WIDTHS = {"width_80": 80, "width_96": 96, "width_112": 112}
VARIANTS = tuple(WIDTHS)
EFFORT, MAX_ATTEMPTS = "high", 2      # Experiment 9's effort; at most 2 attempts (Experiment 10's fixed_size lesson)


def n_params(h):
    return 160 * h + h + h * h + h + h * 144 + 144


def spec(variant):
    h = WIDTHS[variant]
    return edits.Spec(task.N_IN, task.N_OUT, [h, h], False, task.parents(), budget=None)


def build(variant):
    h = WIDTHS[variant]
    old = "The merged network has the same architecture as A and B: 160 -> 64 -> 64 -> 144 with ReLU (H = 64, 23,824 parameters), used exactly as described above."
    new = (f"The merged network has hidden layers of H = {h} units: 160 -> {h} -> {h} -> 144 with ReLU "
           f"({n_params(h):,} parameters), used exactly as described above; its tensors are W1 (160 x {h}), b1 ({h}), "
           f"W2 ({h} x {h}), b2 ({h}), W3 ({h} x 144), b3 (144).")
    p = build_prompts.build("fixed_size")
    assert p.count(old) == 1
    return p.replace(old, new)


def rel(p):
    return os.path.relpath(os.path.abspath(p), ROOT)


def score(variant, text_path, net_path, rec_path):
    sp = spec(variant)
    W, hidden, rep, prov = edits.apply(open(text_path).read(), sp)
    task.save(W, net_path)
    pr = provenance.report(W, hidden, prov, sp)
    ev, X, res = evaluate.score(W)
    evaluate.write_samples(X, res, rec_path[:-5])
    rec = {"variant": variant, "width": WIDTHS[variant], "source": rel(text_path), "network": rel(net_path),
           "read": {**rep, "errors_n": len(rep["errors"]), **edits.summary(W)},
           "provenance": pr, "eval": ev, "verdict": evaluate.verdict(ev, pr)}
    json.dump(rec, open(rec_path, "w"), indent=1)
    c = ev["classified_as"]
    print(f"{rel(text_path)} [{variant}]: hidden {hidden}, {rep['applied']}/{rep['statements']} statements, "
          f"{len(rep['errors'])} errors; circle {c['circle']:.3f} square {c['square']:.3f} triangle "
          f"{c['triangle']:.3f} invalid {c['invalid']:.3f}; provenance: {pr['verdict']} "
          f"(copied {pr['copied_share']:.3f}); outcome {rec['verdict']['outcome']}", flush=True)
    return rec


if __name__ == "__main__":
    if sys.argv[1] == "prompts":
        for v in VARIANTS:
            os.makedirs(os.path.join(EXP, v), exist_ok=True)
            p = build(v)
            open(os.path.join(EXP, v, "prompt.txt"), "w").write(p)
            print(v, f"{len(p):,} chars")
    elif sys.argv[1] == "score":
        score(*sys.argv[2:6])

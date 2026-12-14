"""Experiment 16, TinyImageNet ViTs: how many training images does a start need to be as good as the parents?

Every start is trained with vit_train.train (the parents' optimizer settings, this experiment's augmentation) under
two schedules and scored on the test set (`valid`) on the way:
  recipe     5 % warm-up, then cosine over the budget, peak 3e-4 (the parents' schedule, compressed to the budget)
  finetune   constant 1e-4, no warm-up
Budget 20 epochs (15,620 steps, 2.0 million images). A run ends 2 epochs after its test loss is at or below the
parents' mean test loss (no margin), or at the budget. Two seeds each.

Starts: scratch (plain ViT), scratch_canonical (the same initialization in the canonical form of Theus et al.'s
merger, in which the two matched midpoints live), parent_A, and the lam = 0.5 network of every path.

<glmc env>/bin/python vit_retrain.py [start ...]
"""
import json, os, sys, time
import numpy as np
import torch
import vit, vit_train as T
from cfg import EXP

EPOCHS, SEEDS, AFTER_EPOCHS = 20, (0, 1), 2
BUDGET = EPOCHS * T.STEPS_PER_EPOCH
PROTOCOLS = {"recipe": {"lr": 3e-4, "warmup": round(0.05 * BUDGET), "total": BUDGET},
             "finetune": {"lr": 1e-4, "warmup": 0, "total": None}}
EVAL_AT = sorted(set(range(0, 800, 100)) | set(range(T.STEPS_PER_EPOCH, BUDGET + 1, T.STEPS_PER_EPOCH // 2)) | {BUDGET})
STARTS = {      # name -> (saved network or None, canonical form?)
    "scratch": (None, False), "scratch_canonical": (None, True), "parent_A": ("A", False),
    "vanilla_mid": ("vanilla_mid", False), "weight_matching_mid": ("weight_matching_mid", True),
    "learned_matching_mid": ("learned_matching_mid", True),
    "theta_r0_mid": ("theta_r0_mid", False), "theta_r100_mid": ("theta_r100_mid", False),
}
OUT = os.path.join(EXP, "vit", "retrain")


def build(start, seed):
    state, canonical = STARTS[start]
    if state is None:
        m = vit.fresh(seed)
        if canonical:
            vit.glmc()[1].canonicalize_vit(m)
        return m
    if state == "A":
        return vit.parent("A")
    sd = vit.load_state(state)
    return vit.canonical_from(sd) if canonical else vit.plain_from(sd)


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(EXP, "vit", "retrain.log"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        logf.flush()
    par = {w: dict(zip(("loss", "acc"), vit.evaluate(vit.parent(w).to(vit.DEVICE)))) for w in "AB"}
    level = float(np.mean([par[w]["loss"] for w in "AB"]))
    after = AFTER_EPOCHS * T.STEPS_PER_EPOCH

    def stop(curve):
        hit = [c["step"] for c in curve if c["loss"] <= level]
        return bool(hit) and curve[-1]["step"] >= hit[0] + after
    for start in sys.argv[1:] or list(STARTS):
        state = STARTS[start][0]
        if state not in (None, "A") and not os.path.exists(vit.state_path(state)):
            log(f"{start}: no network yet, skipped")
            continue
        path = os.path.join(OUT, start + ".json")
        rec = json.load(open(path)) if os.path.exists(path) else {
            "start": start, "parents": par, "level_no_margin": level, "protocols": PROTOCOLS, "budget_steps": BUDGET,
            "batch": T.BATCH, "runs": {}}
        for protocol in PROTOCOLS:
            for seed in SEEDS:
                key = f"{protocol}/seed{seed}"
                if key in rec["runs"]:
                    continue
                t0 = time.time()
                model = build(start, seed)
                curve = T.train(model, PROTOCOLS[protocol], BUDGET, seed, EVAL_AT, stop=stop)
                hit = [c["step"] for c in curve if c["loss"] <= level]
                rec["runs"][key] = {"curve": curve, "ended_at": curve[-1]["step"], "reached_parents_at": hit[0] if hit else None,
                                    "parameters": sum(p.numel() for p in model.parameters())}
                vit.dump(rec, path)
                best = max(curve, key=lambda c: c["acc"])
                log(f"{start} {key}: start {curve[0]['loss']:.3f}/{100 * curve[0]['acc']:.1f} %, parents' loss (no margin) after "
                    f"{hit[0] if hit else None} steps, ended at {curve[-1]['step']}, lowest loss {min(c['loss'] for c in curve):.3f}, "
                    f"best accuracy {100 * best['acc']:.1f} %, {time.time() - t0:.0f} s")
                del model
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

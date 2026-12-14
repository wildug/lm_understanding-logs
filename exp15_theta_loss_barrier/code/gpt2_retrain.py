"""Experiment 15, GPT-2 part: how much training does an interpolated network need to get back to the parents' loss?

Every start is trained on the TinyShakespeare training split and its validation and test loss are recorded on the
way. "Back at the parents' loss" = the first evaluated step whose test loss is at or below the mean test loss of the
two parents (the loss Theus et al. plot); the same is recorded for the validation loss, on which the parents were
early-stopped. Two protocols:
  recipe     the parents' own training recipe (Theus et al.'s train.py: AdamW, learning rate 3e-4 with 185 warm-up
             steps and a cosine decay over 3,700 steps, weight decay 0.01, batch 32, gradient clipping at 1,
             dropout 0.1), stopped after 800 steps, where the parents' runs ended (best checkpoint: step 550).
  finetune   the same optimizer at a constant learning rate of 1e-4, no warm-up, 800 steps.
Starts: `scratch` (a fresh GPT-2), the parent A itself, the lam = 0.5 network of every interpolation path, and Theta's
round trip of A. Three seeds each (order of the training blocks and dropout; for `scratch` also the initialization).

<glmc env>/bin/python gpt2_retrain.py [start ...]        default: all starts whose network exists
"""
import json, math, os, sys, time
import numpy as np
import torch
from transformers import GPT2LMHeadModel
import gpt2_common as g
from paths import CACHE, EXP

STEPS = 800
EVAL_AT = sorted(set(list(range(0, 100, 10)) + list(range(100, STEPS + 1, 25))))
SEEDS = (0, 1, 2)
PROTOCOLS = {"recipe": {"lr": 3e-4, "warmup": 185, "total": 3700}, "finetune": {"lr": 1e-4, "warmup": 0, "total": None}}
BATCH, WEIGHT_DECAY, CLIP = 32, 0.01, 1.0
STARTS = {      # name -> (state in CACHE/gpt2_states or None, reparametrized architecture?)
    "scratch": (None, False), "parent_A": ("parent_A", False),
    "vanilla_mid": ("vanilla_mid", False),
    "weight_matching_mid": ("weight_matching_mid", True), "learned_matching_mid": ("learned_matching_mid", True),
    "lat_lerp_r100_mid": ("lat_lerp_r100_mid", False), "lat_lerp_delta_r100_mid": ("lat_lerp_delta_r100_mid", False),
    "lat_slerp_r100_mid": ("lat_slerp_r100_mid", False), "rt_A_r100": ("rt_A_r100", False),
    "lat_lerp_r10_mid": ("lat_lerp_r10_mid", False), "lat_lerp_r0_mid": ("lat_lerp_r0_mid", False),
}
OUT = os.path.join(EXP, "gpt2", "retrain")


def build(start, seed):
    state, reparam = STARTS[start]
    torch.manual_seed(seed)
    if state is None:
        return GPT2LMHeadModel(g.config()).to(g.DEVICE)          # the configuration of the parents; fresh weights
    sd = g.parent_state("A") if state == "parent_A" else g.load_state(state)
    if reparam:
        from gpt2_weight_paths import rebuild
        return rebuild(sd)
    m = GPT2LMHeadModel(g.config())
    m.load_state_dict(sd, strict=False)
    return m.to(g.DEVICE)


def lr_at(step, p):
    if step < p["warmup"]:
        return p["lr"] * step / p["warmup"]
    if p["total"] is None:
        return p["lr"]
    return p["lr"] * 0.5 * (1 + math.cos(math.pi * (step - p["warmup"]) / (p["total"] - p["warmup"])))


def run(start, protocol, seed):
    p = PROTOCOLS[protocol]
    model = build(start, seed)
    decay = [q for n, q in model.named_parameters() if not (n.endswith("bias") or ".ln_" in n)]
    rest = [q for n, q in model.named_parameters() if n.endswith("bias") or ".ln_" in n]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": rest, "weight_decay": 0.0}],
                            lr=p["lr"], betas=(0.9, 0.999), eps=1e-8)
    train = g.blocks("train").to(g.DEVICE)
    gen = torch.Generator().manual_seed(1000 + seed)
    torch.manual_seed(2000 + seed)                               # dropout
    curve, order, pos, recent = [], torch.randperm(len(train), generator=gen), 0, []
    for step in range(STEPS + 1):
        if step in EVAL_AT:
            model.eval()
            curve.append({"step": step, "validation": g.loss_of(model, "validation"), "test": g.loss_of(model, "test"),
                          "train_recent": float(np.mean(recent)) if recent else None})
            recent = []
        if step == STEPS:
            break
        model.train()
        if pos + BATCH > len(order):                             # a new epoch (the last incomplete batch is dropped)
            order, pos = torch.randperm(len(train), generator=gen), 0
        b = train[order[pos:pos + BATCH]]
        pos += BATCH
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, p)
        loss = model(input_ids=b, labels=b).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        recent.append(float(loss))
    return curve


def summarize(curve, levels):
    """levels: the parents' mean test and validation loss. The first evaluated step at or below each, the best
    validation loss and the test loss there, and the lowest test loss on the way."""
    out = {}
    for split in ("test", "validation"):
        hit = [c["step"] for c in curve if c[split] <= levels[split]]
        out[f"steps_to_parents_{split}_loss"] = hit[0] if hit else None
    best = min(curve, key=lambda c: c["validation"])
    low = min(curve, key=lambda c: c["test"])
    return {**out, "best_validation": best["validation"], "best_validation_step": best["step"],
            "test_at_best_validation": best["test"], "lowest_test": low["test"], "lowest_test_step": low["step"],
            "start_validation": curve[0]["validation"], "start_test": curve[0]["test"]}


def main():
    os.makedirs(OUT, exist_ok=True)
    levels = {s: float(np.mean([g.loss_of_state(g.parent_state(w), s) for w in "AB"])) for s in ("test", "validation")}
    wanted = sys.argv[1:] or list(STARTS)
    for start in wanted:
        state = STARTS[start][0]
        if state not in (None, "parent_A") and not os.path.exists(os.path.join(CACHE, "gpt2_states", state + ".safetensors")):
            print(f"{start}: no network yet, skipped", flush=True)
            continue
        path = os.path.join(OUT, start + ".json")
        rec = json.load(open(path)) if os.path.exists(path) else {"start": start, "parents_mean_loss": levels, "runs": {}}
        for protocol in PROTOCOLS:
            for seed in SEEDS:
                key = f"{protocol}/seed{seed}"
                if key in rec["runs"]:
                    continue
                t0 = time.time()
                curve = run(start, protocol, seed)
                rec["runs"][key] = {"curve": curve, **summarize(curve, levels)}
                g.dump(rec, path)
                s = rec["runs"][key]
                print(f"{start} {key}: start test {s['start_test']:.3f}, parents' test loss after "
                      f"{s['steps_to_parents_test_loss']} steps, lowest test {s['lowest_test']:.3f} at step "
                      f"{s['lowest_test_step']}, best val {s['best_validation']:.3f} at step "
                      f"{s['best_validation_step']} (test {s['test_at_best_validation']:.3f}), {time.time() - t0:.0f} s",
                      flush=True)


if __name__ == "__main__":
    main()

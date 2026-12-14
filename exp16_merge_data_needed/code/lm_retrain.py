"""Experiment 16, language models: how much training data does a start need to be as good as the parents?

A start is trained on the setting's training data and scored on the test split of every corpus of the setting on
the way. Batch 32 sequences of 256 tokens; for a two-corpus setting 16 from each corpus. AdamW, weight decay 0.01,
gradient clipping at 1 (the parents' settings). Two schedules, the two protocols of Experiment 15:
  recipe     warm-up, then cosine, peak 3e-4 (shk: the parents' 185 warm-up steps and 3,700-step cosine, stopped at
             800 as their runs were; cross: 120 warm-up steps, cosine over the 2,400-step budget)
  finetune   constant 1e-4, no warm-up
Three seeds each (data order and dropout; for scratch also the initialization). A run ends 200 steps after every
corpus's test loss is at or below its parent's (no margin), or at the budget.

Starts: scratch (plain GPT-2), scratch_reparam (the same initialization written in the re-parametrized form of
Theus et al.'s merger, in which the two matched midpoints live), the parents, and the lam = 0.5 network of every
path. For the pair `shk` only scratch_reparam is run here; its other starts are Experiment 15's records.

<glmc env>/bin/python lm_retrain.py <setting> [start ...]
"""
import json, math, os, sys, time
import numpy as np
import torch
from transformers import GPT2LMHeadModel
import lm
from cfg import E15, EXP, LM_SETTINGS

BATCH, WEIGHT_DECAY, CLIP, SEEDS, AFTER = 32, 0.01, 1.0, (0, 1, 2), 200
BUDGET = {"shk": 800, "cross": 2400}
PROTOCOLS = {
    "shk": {"recipe": {"lr": 3e-4, "warmup": 185, "total": 3700}, "finetune": {"lr": 1e-4, "warmup": 0, "total": None}},
    "cross": {"recipe": {"lr": 3e-4, "warmup": 120, "total": 2400}, "finetune": {"lr": 1e-4, "warmup": 0, "total": None}},
}
STARTS = {      # name -> (saved network or None, re-parametrized architecture?)
    "scratch": (None, False), "scratch_reparam": (None, True), "parent_A": ("A", False), "parent_B": ("B", False),
    "vanilla_mid": ("vanilla_mid", False), "weight_matching_mid": ("weight_matching_mid", True),
    "learned_matching_mid": ("learned_matching_mid", True),
    "theta_r0_mid": ("theta_r0_mid", False), "theta_r100_mid": ("theta_r100_mid", False),
}
DEFAULT = {"shk": ["scratch_reparam"],
           "cross": ["scratch", "scratch_reparam", "parent_A", "parent_B", "vanilla_mid", "weight_matching_mid",
                     "learned_matching_mid", "theta_r0_mid", "theta_r100_mid"]}


def eval_grid(budget):
    return sorted(set(range(0, 100, 10)) | set(range(100, min(budget, 800) + 1, 25)) | set(range(800, budget + 1, 50)))


def reparametrized(model):
    """The same function in the form of their merger (RMSNorm, attention as full circuits): their merger of the
    network with itself, written out at lam = 1."""
    sys.path.insert(0, os.path.join(E15, "code"))
    import copy
    import gpt2_weight_paths as W15
    a, b = copy.deepcopy(model).cpu().eval(), copy.deepcopy(model).cpu().eval()
    for m in (a, b):
        m.config.attn_implementation = "eager"
        m._attn_implementation = "eager"
    mm = W15.glmc_merger.GPTMerger(a, b, token_freqs=None, permutations_only=False)
    wrapper = W15.glmc_merger.GPTMergerWrapper(config=a.config, merger_model=mm).to(lm.DEVICE).eval()
    out = W15.materialize(wrapper, 1.0)
    x = lm.blocks("shk", "test")[:4]
    with torch.no_grad():
        diff = float((model.to(lm.DEVICE).eval()(input_ids=x).logits - out(input_ids=x).logits).abs().max())
    return out, diff


def build(setting, start, seed):
    state, reparam = STARTS[start]
    torch.manual_seed(seed)
    if state is None:
        m = GPT2LMHeadModel(lm.config()).to(lm.DEVICE)
        if not reparam:
            return m, None
        return reparametrized(m)
    if state in ("A", "B"):
        return lm.model_from(lm.parent_state(LM_SETTINGS[setting][state])), None
    sd = lm.load_state(setting, state)
    if reparam:
        sys.path.insert(0, os.path.join(E15, "code"))
        from gpt2_weight_paths import rebuild
        return rebuild(sd), None
    return lm.model_from(sd), None


def lr_at(step, p):
    if step < p["warmup"]:
        return p["lr"] * step / p["warmup"]
    if p["total"] is None:
        return p["lr"]
    return p["lr"] * 0.5 * (1 + math.cos(math.pi * (step - p["warmup"]) / (p["total"] - p["warmup"])))


def run(setting, start, protocol, seed, levels, log=None):
    p, budget = PROTOCOLS[setting][protocol], BUDGET[setting]
    data = LM_SETTINGS[setting]["data"]
    model, reparam_diff = build(setting, start, seed)
    decay = [q for n, q in model.named_parameters() if not (n.endswith("bias") or ".ln_" in n)]
    rest = [q for n, q in model.named_parameters() if n.endswith("bias") or ".ln_" in n]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": rest, "weight_decay": 0.0}],
                            lr=p["lr"], betas=(0.9, 0.999), eps=1e-8)
    train = [lm.blocks(d, "train") for d in data]
    per = BATCH // len(data)
    gen = torch.Generator().manual_seed(1000 + seed)
    torch.manual_seed(2000 + seed)                               # dropout
    order = [torch.randperm(len(t), generator=gen) for t in train]
    pos = [0] * len(data)
    curve, recent, grid, reached = [], [], set(eval_grid(budget)), None
    for step in range(budget + 1):
        if step in grid:
            row = {"step": step, "sequences": step * BATCH, **lm.losses(model, setting),
                   "train_recent": float(np.mean(recent)) if recent else None}
            curve.append(row)
            recent = []
            if reached is None and all(row["test"][d] <= levels[d] for d in data):
                reached = step
            if log and (step % 200 == 0 or reached == step):
                log(f"      step {step}: test " + ", ".join(f"{d} {row['test'][d]:.4f}" for d in data))
            if reached is not None and step >= reached + AFTER:
                break
        if step == budget:
            break
        model.train()
        parts = []
        for i, t in enumerate(train):
            if pos[i] + per > len(order[i]):                     # a new pass over this corpus
                order[i], pos[i] = torch.randperm(len(t), generator=gen), 0
            parts.append(t[order[i][pos[i]:pos[i] + per].to(t.device)])
            pos[i] += per
        b = torch.cat(parts)
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, p)
        loss = model(input_ids=b, labels=b).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        recent.append(float(loss))
    return {"curve": curve, "ended_at": curve[-1]["step"], "reached_parents_at": reached,
            "reparametrization_logit_difference": reparam_diff,
            "parameters": sum(q.numel() for q in model.parameters())}


def main():
    setting = sys.argv[1]
    wanted = sys.argv[2:] or DEFAULT[setting]
    s = LM_SETTINGS[setting]
    out_dir = os.path.join(EXP, "lm", setting, "retrain")
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(EXP, "lm", setting, "retrain.log"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        logf.flush()
    par = {w: lm.losses(lm.model_from(lm.parent_state(s[w])), setting) for w in "AB"}
    # the level to reach on a corpus: the test loss of the better parent on it (for two corpora: its specialist)
    levels = {d: min(par[w]["test"][d] for w in "AB") if len(s["data"]) > 1 else
              float(np.mean([par[w]["test"][d] for w in "AB"])) for d in s["data"]}
    log(f"{setting}: levels (no margin) {levels}")
    for start in wanted:
        state = STARTS[start][0]
        if state not in (None, "A", "B") and not os.path.exists(lm.state_path(setting, state)):
            log(f"{start}: no network yet, skipped")
            continue
        path = os.path.join(out_dir, start + ".json")
        rec = json.load(open(path)) if os.path.exists(path) else {
            "setting": setting, "start": start, "parents": par, "levels_no_margin": levels,
            "protocols": PROTOCOLS[setting], "budget": BUDGET[setting], "runs": {}}
        for protocol in PROTOCOLS[setting]:
            for seed in SEEDS:
                key = f"{protocol}/seed{seed}"
                if key in rec["runs"]:
                    continue
                t0 = time.time()
                r = rec["runs"][key] = run(setting, start, protocol, seed, levels)
                lm.dump(rec, path)
                c = r["curve"]
                log(f"{start} {key}: start " + "/".join(f"{c[0]['test'][d]:.3f}" for d in s["data"]) +
                    f", parents' level (no margin) after {r['reached_parents_at']} steps, ended at {r['ended_at']}, lowest "
                    + "/".join(f"{min(x['test'][d] for x in c):.3f}" for d in s["data"]) + f", {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

"""Experiment 16, TinyImageNet ViTs: one training loop for every start.

The optimizer settings are the parents' (their stored training arguments: AdamW, weight decay 0.05, batch 128, label
smoothing 0.1, gradient clipping at 1); the augmentation is vit.augment. The learning-rate schedule is given by the
caller. Evaluation: plain cross-entropy and top-1 accuracy on the `valid` split, at the listed numbers of steps.
"""
import math, time
import numpy as np
import torch
import vit

BATCH, WEIGHT_DECAY, CLIP, SMOOTH = 128, 0.05, 1.0, 0.1
STEPS_PER_EPOCH = 100_000 // BATCH          # 781; the last incomplete batch of an epoch is dropped


def lr_at(step, sched):
    """sched: {'lr', 'warmup' (steps), 'total' (steps of the cosine, or None for a constant rate)}"""
    if step < sched["warmup"]:
        return sched["lr"] * step / sched["warmup"]
    if sched["total"] is None:
        return sched["lr"]
    return sched["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - sched["warmup"]) / (sched["total"] - sched["warmup"]))))


def train(model, sched, steps, seed, eval_at, stop=None, log=None, amp=True):
    """Trains `model` in place. eval_at: sorted steps at which to evaluate (0 = before training). stop(curve) -> True
    ends the run early. Returns the curve [{step, images, loss, acc, train_loss}]."""
    model.to(vit.DEVICE)
    decay = [p for p in model.parameters() if p.ndim >= 2]         # as the Trainer: all but biases and norm weights
    rest = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": rest, "weight_decay": 0.0}],
                            lr=sched["lr"], betas=(0.9, 0.999), eps=1e-8)
    x, y = vit.data("train")
    gen = torch.Generator(device=vit.DEVICE).manual_seed(1000 + seed)
    torch.manual_seed(2000 + seed)
    curve, recent, order, pos, t0 = [], [], torch.randperm(len(x), generator=gen, device=vit.DEVICE), 0, time.time()
    eval_at = set(eval_at)
    for step in range(steps + 1):
        if step in eval_at:
            l, a = vit.evaluate(model)
            curve.append({"step": step, "images": step * BATCH, "loss": l, "acc": a,
                          "train_loss": float(np.mean(recent)) if recent else None})
            recent = []
            if log:
                log(f"    step {step:6d} ({step / STEPS_PER_EPOCH:5.1f} epochs): valid loss {l:.4f}, acc {100 * a:.2f} %, "
                    f"{time.time() - t0:.0f} s")
            if stop and stop(curve):
                break
        if step == steps:
            break
        model.train()
        if pos + BATCH > len(order):
            order, pos = torch.randperm(len(x), generator=gen, device=vit.DEVICE), 0
        idx = order[pos:pos + BATCH]
        pos += BATCH
        for g in opt.param_groups:
            g["lr"] = lr_at(step, sched)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = vit.forward(model, vit.augment(x[idx], gen))
        loss = torch.nn.functional.cross_entropy(logits.float(), y[idx], label_smoothing=SMOOTH)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        recent.append(float(loss.detach()))
    return curve

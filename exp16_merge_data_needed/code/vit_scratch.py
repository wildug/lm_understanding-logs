"""Experiment 16, TinyImageNet: a ViT trained from scratch with the parents' recipe (their stored training arguments:
150 epochs, AdamW 3e-4, 5 % warm-up, cosine, weight decay 0.05, batch 128, label smoothing 0.1; the augmentation is
this experiment's, see vit.augment). The reference for "how much data does training from scratch need", and before
the freeze the check that this recipe reaches the parents' level at all.

<glmc env>/bin/python vit_scratch.py <seed> [epochs]
"""
import os, sys, time
import torch
import vit, vit_train as T
from cfg import EXP

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    seed = int(sys.argv[1])
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    steps = epochs * T.STEPS_PER_EPOCH
    sched = {"lr": 3e-4, "warmup": round(0.05 * steps), "total": steps}
    out = os.path.join(EXP, "vit", "scratch", f"seed{seed}.json")
    logf = open(os.path.join(EXP, "vit", "scratch", f"seed{seed}.log"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        logf.flush()
    par = {w: vit.evaluate(vit.parent(w).to(vit.DEVICE)) for w in "AB"}
    log(f"scratch seed {seed}: {epochs} epochs = {steps} steps, schedule {sched}; parents (loss, acc): {par}")
    eval_at = [e * T.STEPS_PER_EPOCH for e in range(epochs + 1)]
    model = vit.fresh(seed)
    curve = T.train(model, sched, steps, seed, eval_at, log=log)
    vit.save_state(model.state_dict(), f"scratch_seed{seed}")
    vit.dump({"seed": seed, "epochs": epochs, "schedule": sched, "parents": par, "curve": curve}, out)
    best = max(curve, key=lambda c: c["acc"])
    low = min(curve, key=lambda c: c["loss"])
    log(f"done: best accuracy {100 * best['acc']:.2f} % at epoch {best['step'] // T.STEPS_PER_EPOCH} (loss {best['loss']:.4f}); "
        f"lowest loss {low['loss']:.4f} at epoch {low['step'] // T.STEPS_PER_EPOCH} (acc {100 * low['acc']:.2f} %)")


if __name__ == "__main__":
    main()

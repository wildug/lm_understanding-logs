"""Experiment 16, TinyImageNet ViTs, weight-space side: Theus et al.'s three paths between the two parents with
their code (vit_glmc), and the lam = 0.5 networks for retraining.

  vanilla           lam * A + (1 - lam) * B on the stored weights
  weight_matching   both parents in their canonical form, B aligned to A by weight_matching_vit (15 iterations)
  learned_matching  their ViTMerger, started at weight matching and trained as in their eval_vit_ref.py: 6 epochs
                    over the 100,000 training images without augmentation, batch 256, AdamW 1e-3, no weight decay,
                    cosine, coefficient drawn from [0.4, 0.6]. Their loop keeps the last alignment.
While the alignment trains, the lam = 0.5 network is evaluated on the test set (learned_steps.json), so the images
that learned matching itself consumes can be counted. Three seeds; the first one gives the path and the midpoint.

<glmc env>/bin/python vit_paths.py [seed ...]
"""
import copy, json, math, os, random, sys, time
import torch
import vit
from cfg import EXP, GLMC, LAMS

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
SEEDS = (0, 1, 2)
EPOCHS, BATCH, LR = 6, 256, 1e-3
OUT = os.path.join(EXP, "vit")
STORED = os.path.join(GLMC, "vit_selfsample_results", "results.json")     # their numbers for vanilla and weight matching


def point(model):
    l, a = vit.evaluate(model)
    return {"loss": l, "acc": a}


def sweep(fn, log):
    out = {f"{lam:.1f}": point(fn(lam)) for lam in LAMS}
    log("   " + "  ".join(f"{k}: {v['loss']:.3f}/{100 * v['acc']:.1f}" for k, v in out.items()))
    return out


def merged_model(merger, lam):
    m = copy.deepcopy(merger.model0)
    m.load_state_dict({k: v.detach() for k, v in merger.merged_state_dict(lam).items()})
    return m


def train_alignment(merger, seed, log):
    """Their train_merger loop (eval_vit_ref.py), with the midpoint evaluated on the way."""
    torch.manual_seed(seed)
    random.seed(seed)
    merger.to(vit.DEVICE).train()
    opt = torch.optim.AdamW(merger.alignment_parameters(), lr=LR, weight_decay=0.0)
    x, y = vit.data("train")
    per_epoch = math.ceil(len(x) / BATCH)
    total = per_epoch * EPOCHS
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    eval_at = set(range(0, 200, 20)) | set(range(200, 800, 50)) | set(range(800, total + 1, 100)) | {total}
    curve, step, t0 = [], 0, time.time()

    def measure():
        merger.eval()
        with torch.no_grad():
            row = {"step": step, "images": step * BATCH, **point(merged_model(merger, 0.5))}
        merger.train()
        curve.append(row)
        log(f"    step {step:5d}: midpoint loss {row['loss']:.4f}, acc {100 * row['acc']:.2f} %, {time.time() - t0:.0f} s")
    for epoch in range(EPOCHS):
        perm = torch.randperm(len(x))
        for s in range(per_epoch):
            if step in eval_at:
                measure()
            idx = perm[s * BATCH:(s + 1) * BATCH].to(vit.DEVICE)
            coeff = random.uniform(0.4, 0.6)
            loss = torch.nn.functional.cross_entropy(merger(vit.to_input(x[idx]), coeff), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
    measure()
    merger.eval()
    return {"curve": curve, "total_steps": total, "seconds_per_step": round((time.time() - t0) / total, 3)}


def main():
    seeds = [int(a) for a in sys.argv[1:]] or SEEDS
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "paths.log"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        logf.flush()
    vm, vu, vw = vit.glmc()
    stored = json.load(open(STORED))
    res = {"lams": LAMS, "convention": "lam = weight of A (their model_0, seed 0); lam = 0 is B (seed 42)", "paths": {},
           "parents": {w: point(vit.parent(w).to(vit.DEVICE)) for w in "AB"}}
    log(f"parents: {res['parents']}")

    log("vanilla")
    a_raw, b_raw = vit.parent("A"), vit.parent("B")
    res["paths"]["vanilla"] = sweep(lambda lam: vm.interpolate_models(a_raw, b_raw, lam).to(vit.DEVICE), log)
    vit.save_state(vm.interpolate_models(a_raw, b_raw, 0.5).state_dict(), "vanilla_mid")

    log("weight matching")
    torch.manual_seed(0)
    random.seed(0)
    m0, m1 = vit.parent("A"), vit.parent("B")
    probe = vit.to_input(vit.data("valid")[0][:8]).cpu()
    ref0, ref1 = m0(pixel_values=probe).logits.detach(), m1(pixel_values=probe).logits.detach()
    vu.canonicalize_vit(m0)
    vu.canonicalize_vit(m1)
    vw.weight_matching_vit(m0, m1, iterations=15, permutations_only=False, align_head_bases=True, verbose=False)
    res["function_preserved"] = {"A": float((m0(pixel_values=probe).logits - ref0).abs().max()),
                                 "B_aligned": float((m1(pixel_values=probe).logits - ref1).abs().max())}
    log(f"  canonical form and alignment keep the functions: max logit change {res['function_preserved']}")
    res["paths"]["weight_matching"] = sweep(lambda lam: vm.interpolate_models(m0, m1, lam).to(vit.DEVICE), log)
    vit.save_state(vm.interpolate_models(m0, m1, 0.5).state_dict(), "weight_matching_mid")
    vit.save_state(m0.state_dict(), "A_canonical")
    res["against_their_stored_results"] = {
        k: {"here_mid": res["paths"][k]["0.5"]["loss"], "stored_mid": stored[k]["loss"][4]} for k in ("vanilla", "weight_matching")}
    log(f"  against their stored results (midpoint loss): {res['against_their_stored_results']}")
    vit.dump(res, os.path.join(OUT, "curves_weights.json"))

    learned = {"settings": {"epochs": EPOCHS, "batch": BATCH, "lr": LR, "weight_decay": 0.0, "coefficient": [0.4, 0.6],
                            "augmentation": "none"}, "runs": {}}
    for seed in seeds:
        log(f"learned matching, seed {seed}")
        torch.manual_seed(seed)
        merger = vm.ViTMerger(copy.deepcopy(m0), copy.deepcopy(m1), learn_orthogonal=True, learn_heads=True, learn_mlp=True)
        learned["runs"][f"seed{seed}"] = train_alignment(merger, seed, log)
        if seed == seeds[0]:
            res["paths"]["learned_matching"] = sweep(lambda lam: merged_model(merger, lam).to(vit.DEVICE), log)
            vit.save_state(merged_model(merger, 0.5).state_dict(), "learned_matching_mid")
            res["learned_matching_from"] = {"seed": seed}
            vit.dump(res, os.path.join(OUT, "curves_weights.json"))
        vit.dump(learned, os.path.join(OUT, "learned_steps.json"))
        del merger
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

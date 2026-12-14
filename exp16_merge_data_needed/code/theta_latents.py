"""Experiment 16: Theta-3B latents of a parent network, without refinement (r0) and after 100 refinement steps
(r100; Adam, learning rate 0.05, toward the network's own weights, as in Experiments 12-15; no data).

Stored in CACHE/latents/<name>_r<r>.pt (float32). The two TinyShakespeare parents were encoded in Experiment 15 and
are read from its cache by theta_paths.py.

<theta env>/bin/python theta_latents.py <name> ...        names: book0 book1 vitA vitB
"""
import json, os, sys, time
import torch
from cfg import CACHE, E15, EXP, LM_PARENTS, VIT

sys.path.insert(0, os.path.join(E15, "code"))
import theta_big as tb          # noqa: E402

LEVELS = (0, 100)
BATCH = 2                       # windows refined together (3 needs 39 GiB; the GPU is shared with the training runs)


def parent_sd(name):
    if name.startswith("vit"):
        return torch.load(os.path.join(VIT[name[3:]], "pytorch_model.bin"), map_location="cpu", weights_only=True)
    from safetensors.torch import load_file
    return load_file(os.path.join(LM_PARENTS[name], "model.safetensors"))


def lape_path(name):
    return os.path.join(EXP, "lape", "vit_vectors.npz" if name.startswith("vit") else "gpt2_vectors.npz")


def latent_path(name, r):
    return os.path.join(CACHE, "latents", f"{name}_r{r}.pt")


def main():
    os.makedirs(os.path.join(CACHE, "latents"), exist_ok=True)
    for name in sys.argv[1:]:
        sd = parent_sd(name)
        tb.build_lape(lape_path(name), {k: tuple(v.shape) for k, v in sd.items()})
        th = tb.ThetaBig(lape_path(name))
        logf = open(os.path.join(EXP, "theta", f"latents_{name}.log"), "a")

        def log(msg):
            print(msg, flush=True)
            logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
            logf.flush()
        log(f"{name}: {sum(v.numel() for v in sd.values()):,} weights in {len(sd)} tensors, {th.n_tokens(sd):,} tokens in "
            f"{len(th.windows(sd)[0])} windows; {tb.THETA}@{tb.THETA_REVISION[:8]}")
        R = th.refiner(sd, batch=BATCH)
        rec = {"name": name, "levels": {}}
        for r in LEVELS:
            t0 = time.time()
            z = R.advance(r, log)
            torch.save(z, latent_path(name, r))
            dec = th.decode(z, sd)
            rec["levels"][f"r{r}"] = {"rel_sq_error": tb.rel_error(dec, sd), "rms_z": float(z.pow(2).mean().sqrt()),
                                      "seconds": round(time.time() - t0, 1)}
            log(f"  {name} r{r}: relative squared error {rec['levels'][f'r{r}']['rel_sq_error']:.4g} "
                f"(refiner: {R.trace[r]:.4g}), RMS of the latents {rec['levels'][f'r{r}']['rms_z']:.3f}, {time.time() - t0:.0f} s")
        rec["trace"] = {str(k): v for k, v in R.trace.items()}
        json.dump(rec, open(os.path.join(EXP, "theta", f"latents_{name}.json"), "w"), indent=1)
        del th, R
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

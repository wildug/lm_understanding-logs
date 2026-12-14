"""SHA-256 of what Experiment 16's results depend on: its code, the code it imports from Experiments 12 and 15,
Theus et al.'s code and checkpoints, and the cached data.

python freeze.py write     writes ../FROZEN.md (the text of ../FROZEN_HEADER.md, then the hashes)
python freeze.py verify    recomputes them
"""
import hashlib, os, sys, time
from cfg import CACHE, CACHE15, EXP, GLMC, GLMC_VIT, LM_PARENTS, ROOT, VIT

OWN = ["cfg.py", "data.py", "lm.py", "lm_paths.py", "lm_retrain.py", "theta_latents.py", "theta_paths.py", "vit.py",
       "vit_train.py", "vit_scratch.py", "vit_paths.py", "vit_retrain.py", "freeze.py"]
FILES = (
    [("repo", f"exp16_merge_data_needed/code/{f}") for f in OWN]
    + [("repo", "exp16_merge_data_needed/lape/gpt2_vectors.npz")]
    + [("repo", f"exp15_theta_loss_barrier/code/{f}") for f in ("theta_big.py", "gpt2_weight_paths.py", "gpt2_common.py",
                                                                "gpt2_data.py", "gpt2_retrain.py", "gpt2_learned_steps.py", "paths.py")]
    + [("repo", f"exp12_theta_merge_diffusion/code/{f}") for f in ("theta_merge.py", "lape.py", "config.py")]
    + [("glmc", f) for f in ("merger.py", "utils.py", "weight_matching.py", "enums.py", "train_merger.py",
                             "splits_tiny_contig/token_freqs.pt", "splits_bookcorpus/token_freqs.pt")]
    + [("glmc", os.path.relpath(os.path.join(p, "model.safetensors"), GLMC)) for p in LM_PARENTS.values()]
    + [("glmc", os.path.relpath(os.path.join(p, "pytorch_model.bin"), GLMC)) for p in VIT.values()]
    + [("vit", f"vit_glmc/{f}") for f in ("merger.py", "utils.py", "weight_matching.py", "enums.py", "eval_vit_ref.py")]
    + [("cache15", f"tinyshakespeare_{s}.npy") for s in ("train", "validation", "test")]
    + [("cache", f"bookcorpus_{s}.npy") for s in ("train", "validation", "test")]
    + [("cache", f"tin_{s}_{x}.npy") for s in ("train", "valid") for x in ("x", "y")]
)
BASE = {"repo": ROOT, "glmc": GLMC, "vit": GLMC_VIT, "cache": CACHE, "cache15": CACHE15}
LABEL = {"repo": "", "glmc": "<Generalized-LMC-fork>/", "vit": "<Generalized-LMC-fork, checkout wm-iterations-sweep>/",
         "cache": "<cache>/", "cache15": "<cache of Experiment 15>/"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def table():
    return {LABEL[b] + f: sha(os.path.join(BASE[b], f)) for b, f in FILES}


if __name__ == "__main__":
    out = os.path.join(EXP, "FROZEN.md")
    if sys.argv[1] == "write":
        t = table()
        with open(out, "w") as f:
            f.write(open(os.path.join(EXP, "FROZEN_HEADER.md")).read())
            f.write(f"\n## Hashes (SHA-256), written {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n| File | SHA-256 |\n|---|---|\n")
            for k, v in t.items():
                f.write(f"| `{k}` | `{v}` |\n")
        print(f"wrote {out}: {len(t)} files")
    else:
        old, hashes = {}, False
        for line in open(out):
            hashes = hashes or line.startswith("## Hashes")
            if hashes and line.startswith("| `"):
                k, v = line.split("` | `")
                old[k[3:]] = v.strip()[:-3]
        new = table()
        print(f"frozen files: {len(new)} changed: {[k for k in new if old.get(k) != new[k]] or 'none'}")

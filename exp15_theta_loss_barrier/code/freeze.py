"""SHA-256 of everything Experiment 15's results depend on: its code, the earlier experiments' code and networks it
imports, Theus et al.'s code and checkpoints, and the tokenized text.

python freeze.py write     writes ../FROZEN.md (the text of ../FROZEN_HEADER.md, then the hashes)
python freeze.py verify    recomputes them
"""
import hashlib, os, sys, time
from paths import CACHE, EXP, GLMC, GPT2_A, GPT2_B, GPT2_MERGER, GPT2_MERGER_META, GPT2_STORED_CURVES, ROOT

OWN = ["paths.py", "gpt2_data.py", "gpt2_common.py", "theta_big.py", "gpt2_theta.py", "gpt2_weight_paths.py",
       "gpt2_retrain.py", "ddpm_common.py", "ddpm_theta.py", "ddpm_score.py", "ddpm_retrain.py", "freeze.py"]
FILES = (
    [("repo", f"exp15_theta_loss_barrier/code/{f}") for f in OWN]
    + [("repo", "exp15_theta_loss_barrier/lape/gpt2_vectors.npz")]
    + [("repo", f"exp12_theta_merge_diffusion/{f}") for f in ("code/theta_merge.py", "code/lape.py", "code/config.py",
                                                              "lape/vectors.npz")]
    + [("repo", f"exp9_merge_diffusion/code/{f}") for f in ("task.py", "edits.py", "evaluate.py", "ddpm.py",
                                                            "classifier.py", "classifier_cnn.pt", "classifier_tau.json",
                                                            "shapes.py")]
    + [("repo", "exp9_merge_diffusion/baselines/edits/weight_matching.json"),
       ("repo", "exp2_diffusion/networks/d88aba69.npz"), ("repo", "exp2_diffusion/networks/a6a9dfb7.npz")]
    + [("glmc", f) for f in ("merger.py", "utils.py", "weight_matching.py", "enums.py", "eval.py", "train.py",
                             "splits_tiny_contig/token_freqs.pt")]
    + [("glmc", os.path.relpath(p, GLMC)) for p in (os.path.join(GPT2_A, "model.safetensors"),
                                                    os.path.join(GPT2_B, "model.safetensors"), GPT2_MERGER,
                                                    GPT2_MERGER_META, GPT2_STORED_CURVES)]
    + [("cache", f"tinyshakespeare_{s}.npy") for s in ("train", "validation", "test")]
    + [("cache", "ddpm_data.npz")]
)
BASE = {"repo": ROOT, "glmc": GLMC, "cache": CACHE}
LABEL = {"repo": "", "glmc": "<Generalized-LMC-fork>/", "cache": "<cache>/"}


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
            hashes = hashes or line.startswith("## Hashes")      # the plan above has tables of its own
            if hashes and line.startswith("| `"):
                k, v = line.split("` | `")
                old[k[3:]] = v.strip()[:-3]
        new = table()
        changed = [k for k in new if old.get(k) != new[k]]
        print(f"frozen files: {len(new)} changed: {changed or 'none'}")

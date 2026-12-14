"""Locations and settings of Experiment 16. Large arrays (tokens, images, networks, latents) live outside the
repository in CACHE; Experiment 15's cache is read for what that experiment already computed.
"""
import os

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(EXP)
E15 = os.path.join(ROOT, "exp15_theta_loss_barrier")
CACHE = os.path.expanduser("~/.cache/opus55_harness/exp16")
CACHE15 = os.path.expanduser("~/.cache/opus55_harness/exp15")
GLMC = os.path.join(os.path.dirname(ROOT), "Generalized-LMC-fork")     # Theus et al.'s repository (read only)
GLMC_VIT = os.path.join(GLMC, ".claude", "worktrees", "wm-iterations-sweep")   # its checkout that has vit_glmc/
TOKENIZER = os.path.join(GLMC, "gpt2_tokenizer")
BLOCK = 256

LM_PARENTS = {      # all: GPT-2, 6 layers, 4 heads, width 256, 30,536,192 weights
    "shk0": os.path.join(GLMC, "checkpoint-TinyShakespeare", "gpt2_tinyshakespeare_seed0_nembd256"),
    "shk1": os.path.join(GLMC, "checkpoint-TinyShakespeare", "gpt2_tinyshakespeare_seed1_nembd256"),
    "book0": os.path.join(GLMC, "checkpoint-BookCorpus", "gpt2_bookcorpus_seed0_nembd256"),
    "book1": os.path.join(GLMC, "checkpoint-BookCorpus", "gpt2_bookcorpus_seed1_nembd256"),
}
LM_SPLITS = {"shk": os.path.join(GLMC, "splits_tiny_contig"), "book": os.path.join(GLMC, "splits_bookcorpus")}
LM_BLOCKS = {"shk": os.path.join(CACHE15, "tinyshakespeare_{split}.npy"),
             "book": os.path.join(CACHE, "bookcorpus_{split}.npy")}
LM_SETTINGS = {     # lam = 1 is A, lam = 0 is B; data: the datasets the merged network should be good at
    "shk": {"A": "shk0", "B": "shk1", "data": ("shk",)},                 # same data, two seeds (Experiment 15's pair)
    "cross": {"A": "shk0", "B": "book1", "data": ("shk", "book")},       # two datasets, two seeds
    "cross_same_seed": {"A": "shk0", "B": "book0", "data": ("shk", "book")},   # two datasets, the same seed
}

VIT = {"A": os.path.join(GLMC, "checkpoint-TinyImageNet", "checkpoint_model_A", "best"),     # seed 0;  lam = 1
       "B": os.path.join(GLMC, "checkpoint-TinyImageNet", "checkpoint_model_B", "best")}     # seed 42; lam = 0
TIN_ARROW = os.path.join(GLMC, "hf_cache", "zh-plus___tiny-imagenet", "default", "0.0.0",
                         "5a77092c28e51558c5586e9c5eb71a7e17a5e43f", "tiny-imagenet-{split}.arrow")
TIN_MEAN, TIN_STD = (0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)     # as in their eval_vit_ref.py
LAMS = [round(0.1 * i, 1) for i in range(11)]

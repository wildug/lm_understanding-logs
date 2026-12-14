"""Locations used by Experiment 15. Large tensors (tokenized text, GPT-2 state dicts, latents) are kept outside the
repository in CACHE; the repository holds the code, the curves, the training records and the small diffusion networks.
"""
import os

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(EXP)
CACHE = os.path.expanduser("~/.cache/opus55_harness/exp15")
GLMC = os.path.join(os.path.dirname(ROOT), "Generalized-LMC-fork")        # Theus et al.'s repository (read only)
GPT2_A = os.path.join(GLMC, "checkpoint-TinyShakespeare", "gpt2_tinyshakespeare_seed0_nembd256")   # model_dir_0
GPT2_B = os.path.join(GLMC, "checkpoint-TinyShakespeare", "gpt2_tinyshakespeare_seed1_nembd256")   # model_dir_1
GPT2_MERGER_META = os.path.join(GLMC, "merge_seed_0_1_baseline", "merge_meta.json")
GPT2_MERGER = os.path.join(GLMC, "merged_residuals_ablation", "merge_seed_0_1_baseline", "model.safetensors")
#   the trained merger of that run (learned matching); the repository keeps the weights of its merge runs there
GPT2_STORED_SAMPLER = os.path.join(GLMC, "merge_seed_0_1_baseline", "merged_sampler_losses.json")
GPT2_STORED_CURVES = os.path.join(GLMC, "eval_merge_seed_0_1", "merged_coeff_losses_weight_learned_vanilla.json")
SPLITS = os.path.join(GLMC, "splits_tiny_contig")
TOKENIZER = os.path.join(GLMC, "gpt2_tokenizer")
BLOCK = 256
E9 = os.path.join(ROOT, "exp9_merge_diffusion")
E12 = os.path.join(ROOT, "exp12_theta_merge_diffusion")

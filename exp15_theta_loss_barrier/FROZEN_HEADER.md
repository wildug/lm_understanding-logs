# Experiment 15: what was fixed before the runs

Written on 2026-12-11 before the main runs (the Theta refinement of the two GPT-2s, all latent paths, all retraining).

## The question

Experiments 12-14 decoded one merged network from two parents' Theta latents and all of them failed. This experiment
looks at the whole path between the two parents instead of one point: how high is the loss along an interpolation
done in Theta's latent space, compared with interpolation in weight space with and without alignment; and how much
training does the network in the middle of each path need to get back to the parents' level. Two pairs of parents:

- **Diffusion** (Experiments 9 and 12): the circle model A and the square model B, MLPs 160 -> 64 -> 64 -> 144.
  Two different tasks.
- **GPT-2** (Theus et al. 2025, "Generalized Linear Mode Connectivity for Transformers", their repository's
  TinyShakespeare pair): two GPT-2s with 6 layers and 256 dimensions (30.5M weights), seeds 0 and 1. One task, the
  setting of linear mode connectivity. Their repository holds the two networks, their weight-matching and
  learned-matching code and the trained merger of this pair.

## Paths

lam is the weight of A (lam = 1 is A, lam = 0 is B; for GPT-2 A = seed 0 = their model_dir_0), lam = 0, 0.1, ..., 1.

| Path | Pair | What it is |
|---|---|---|
| `vanilla` / `w_lerp` | both | lam A + (1 - lam) B on the stored weights |
| `w_matched_lerp` | diffusion | the same after reordering B's units with Experiment 9's weight matching |
| `weight_matching` | GPT-2 | Theus et al.'s merger before training (their data-free alignment of B to A) |
| `learned_matching` | GPT-2 | their merger after training (their stored checkpoint) |
| `lat_lerp_r<r>` | both | decode(lam z_A + (1 - lam) z_B), latents refined for r = 0, 10, 100 steps |
| `lat_lerp_delta_r<r>` | both | weight-space lerp + [decode(z_lam) - lam decode(z_A) - (1 - lam) decode(z_B)]: the latent path with exact endpoints |
| `lat_slerp_r100` | both | decode of the token-wise spherical interpolation |
| `lat_matched_lerp_r100` (and `_delta`) | diffusion | the latent path between A and the reordered B |

**Primary Theta path: `lat_lerp_r100`** for both pairs. Theta-3B, its conditioning vectors and the refinement rule
are those of Experiments 12-14 (Adam, learning rate 0.05, on the latents, toward the network's own weights, each
window relative to its own squared norm). A GPT-2 is 119,282 tokens in 59 windows.

## Measures

- **Loss.** GPT-2: mean next-token cross-entropy on the test split (the loss of their eval.py). Diffusion: the
  denoising loss on held-out circles and on held-out squares and their mean (`joint`), and Experiment 9's evaluation
  of 1,000 generated samples (shares of circles, squares, invalid; success by its criteria).
- **Barrier of a path** = max over lam of L(lam) - [lam L(A) + (1 - lam) L(B)] with the **exact parents'** losses, so
  a path whose ends are not the parents (Theta's round trips) is charged for it. Also reported: the same with the
  path's own end points, and the loss at lam = 0.5.
- **Retraining.** The lam = 0.5 network of each path is trained further on the task's training data.
  - GPT-2 (`gpt2_retrain.py`): protocol `recipe` = the parents' own recipe, 800 steps; protocol `finetune` =
    constant learning rate 1e-4. Starts: scratch, parent A, the midpoints of all paths, Theta's round trip of A.
    Three seeds. **Primary number: the first evaluated step at which the test loss is at or below the two parents'
    mean test loss, protocol `recipe`, median of the three seeds.** Also the lowest test loss reached.
  - Diffusion (`ddpm_retrain.py`): Adam, learning rate 1e-3, batch 512, circles and squares together, 40,000 steps,
    checkpoints at 0, 30, 100, 300, 1k, 3k, 10k, 20k, 40k. Starts: scratch, each parent, the midpoints. Three
    seeds. **Primary number: the first checkpoint that is a success by Experiment 9's criteria and stays one.**
    The parents' training images are not released; the data are 20,000 samples per shape drawn from the parents
    themselves (`ddpm_common.py`).

## What had been seen before this was written

- Experiments 12-14 (all latent merges of the diffusion pair fail; the parents survive Theta at 100 steps).
- Technical runs of this experiment: Theta's unrefined round trip of GPT-2 A (test loss 10.05, the parent 5.11;
  relative squared error 0.24); ten refinement steps on 8 of the 59 windows (error 0.23 -> 0.13 and 0.26 -> 0.21);
  a dry run of `gpt2_theta.py` at lam = 0, 0.5, 1 with 0 and 1 refinement steps (`lat_lerp` 9.25 / 10.60 / 10.05,
  the delta path's midpoint 8.60); a dry run of `ddpm_theta.py` with 0 and 2 steps (weights only, not scored).
- `gpt2_weight_paths.py` in full: it recomputes Theus et al.'s three curves and agrees with the numbers stored in
  their repository within 2e-6 (midpoints: vanilla 6.66, weight matching 5.23, learned matching 5.07).
- A 60-step test of `gpt2_retrain.py` (seed 0; scratch, parent A, vanilla and learned-matching midpoints).
- The diffusion data set and `ddpm_retrain.py validate` (a circle-only network from scratch with this recipe:
  96.2 % circles, loss 0.158; the parent A: 99.0 %, 0.160).

So the direction of the GPT-2 result is known; the refined paths, every retraining run and all diffusion paths are not.

## Not fixed in advance

The figure (`figures/barrier.py`), the tables and any analysis written after the runs.

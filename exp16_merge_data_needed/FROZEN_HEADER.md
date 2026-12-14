# Experiment 16: plan, fixed before the retraining runs

Written 2026-12-11, after Experiment 15 and its review, at the user's request: focus on the GPT-2 pair, add the
TinyImageNet ViT pair of Theus et al.'s repository and a pair of language models from two corpora, drop the
diffusion pair, and compare cleanly how much training data a merged network needs to be as good as its parents.

## Question

Two trained networks are merged into one at the midpoint of a path. How much training data does that network need
until its test loss is comparable to the parents'? Compared: plain weight averaging, Theus et al.'s weight matching
and learned matching, Theta-3B's latent midpoint, and training from scratch.

## Settings

| Setting | Parent A (lam = 1) | Parent B (lam = 0) | Data |
|---|---|---|---|
| `shk` | GPT-2, TinyShakespeare, seed 0 | GPT-2, TinyShakespeare, seed 1 | TinyShakespeare (Experiment 15's pair) |
| `vit` | ViT, TinyImageNet, seed 0 (their model A) | ViT, TinyImageNet, seed 42 (their model B) | TinyImageNet; `valid` is the test set |
| `cross` | GPT-2, TinyShakespeare, seed 0 | GPT-2, BookCorpus subset, seed 1 | both corpora |
| `cross_same_seed` | GPT-2, TinyShakespeare, seed 0 | GPT-2, BookCorpus subset, seed 0 | both corpora; static paths only |

All four GPT-2s have the same architecture (6 layers, 4 heads, width 256). For `cross` the merged network should be
good at both corpora at once.

## Starts

`scratch`; the same initialization in the re-parametrized (canonical) form of their merger (`scratch_reparam`,
`scratch_canonical`), in which the two matched midpoints live; the parents; and the lam = 0.5 network of `vanilla`,
`weight_matching`, `learned_matching`, `theta_r0`, `theta_r100` (Theta-3B, 0 and 100 refinement steps, linear
interpolation of the latents: Experiment 15's `lat_lerp`).

## The measure

- **Unit:** training examples consumed by gradient steps (sequences of 256 tokens, or images) = steps x batch.
- **Comparable to the parents (primary):** test loss at or below 1.01 x the parents' level. `shk`, `vit`: the mean of
  the two parents' test losses. `cross`: on each corpus the test loss of the parent trained on it, both at the same
  evaluation. Also reported with margins 0 % and 2 %.
- **Schedules:** every start is trained with two schedules, `recipe` (warm-up, cosine, peak 3e-4) and `finetune`
  (constant 1e-4), with the parents' optimizer settings. Seeds: 3 for the language models, 2 for the ViTs.
- **Data needed by a start:** over the two schedules, the smaller median (over seeds) of the examples consumed up to
  the first evaluation that meets the criterion; "not reached" if that median does not exist within the budget
  (`shk` 800 steps, `cross` 2,400 steps, `vit` 20 epochs = 15,620 steps).
- **Learned matching** is charged for its own training: the examples its alignment training consumes until its
  lam = 0.5 network first meets the criterion (3 seeds of the alignment training), plus the retraining of its final
  midpoint if that still misses the criterion.
- **ViT, secondary:** the same with top-1 accuracy (at least 0.99 x the parents' mean accuracy), as far as the runs
  go, and the accuracy at the moment the loss criterion is met. The parents are overfit (99.9 % accuracy on their
  training images) and were selected on accuracy, so their test loss is not a demanding level.
- **Early end of a run:** 200 steps (language models) or 2 epochs (ViT) after the no-margin level is met.
- Also reported: the loss along every path (11 points) and its barrier, as in Experiment 15.

For `shk` the starts other than `scratch_reparam` are Experiment 15's retraining records (same two schedules, 800
steps, 3 seeds), re-read with this criterion; Experiment 15's count of learned matching's alignment steps is reused.

## What had been seen when this was written

- Everything of Experiment 15, so for `shk` the criterion is applied to curves I knew. The 1 % margin was chosen
  knowing that training from scratch and two Theta midpoints of that pair end within 0.01 nats of the exact level.
- `cross_same_seed`: both static paths. `cross`: the vanilla and weight-matching paths and the first 150 steps of
  an alignment training (midpoint 7.15 / 6.53 falling to 5.90 / 5.79).
- `vit`: the parents; the vanilla and weight-matching paths (midpoints 5.716 and 3.548, as stored in their
  repository); the first 100 steps of an alignment training (midpoint loss 2.71); a 300-step test of the
  weight-matching midpoint at constant 1e-4 (2.69 after 100 steps); the first 21 epochs of a 150-epoch run from
  scratch with the parents' schedule (test loss below the parents' from epoch 15, at 38 % accuracy).
- Theta: only the round-trip error of ViT A's latents (0.095 unrefined). No Theta path of `vit` or `cross`, no
  retraining run of `cross`, no `scratch_reparam`, no other ViT retraining.

## Not fixed in advance

The tables, the figures and any analysis written after the runs.

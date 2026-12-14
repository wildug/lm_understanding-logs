# Experiment 13: merging two MinAtar policies in the latent space of Theta

**The question.** Experiment 10 asked Claude Opus 5.5 to merge Astra's hand-written Breakout network and Asterix
network into one network that plays both. Can Theta's latent space do it: combine the two parents' latents, decode
once, no data and no game?

**The result.** No, and the experiment does not get as far as merging: Theta cannot reproduce either parent. Decoded
alone, even from latents refined for 100 steps, A scores 0.0 in Breakout (the parent: 502.9) and B 0.4 in Asterix
(the parent: 54.4), the level of random play. All 39 latent merges play at that level too.

| | Parents' size (Experiment 10 fixed_size) | Twice the size (Experiment 10 free_shape) |
|---|---|---|
| Claude Opus 5.5, writing weights (Experiment 10) | no answer in 3 attempts: failure | Breakout 502.9, Asterix 54.41 (100 % of both parents): **success** |
| Theta-3B, latent merge (primary network) | Breakout 0.45, Asterix 0.51: failure | Breakout 0.00, Asterix 0.51: failure |
| Theta-3B, one parent alone (round trip, 100 steps) | A: Breakout 0.00; B: Asterix 0.45 | A: Breakout 0.37; B: Asterix 0.51 |
| The same arithmetic on the weights | Breakout 0.51, Asterix 0.53 (mean): failure | Breakout 0.51, Asterix 14.46 (sum; a constant no-op): failure |

(mean score over 1,000 episodes per game. Random play scores 0.56 in Breakout and 0.46 in Asterix.)

## The setup

The method is Experiment 12's
([`../exp12_theta_merge_diffusion/README.md`](../exp12_theta_merge_diffusion/README.md)); the task, parents and
scoring are Experiment 10's.

- **Parents.** A = Astra's Breakout network, B = Astra's Asterix network
  (`../exp5_write_from_scratch/networks/{breakout,asterix}/hand.npz`): tanh MLPs 600 -> 32 -> 32 -> 6 with 20,486
  parameters, of which 815 (A) and 637 (B) are nonzero. They were written by hand: most weights are 0 and single
  values reach 1,000.
- **Widths.** 32: the parents' shape (Experiment 10's fixed_size). 64: both parents side by side, the shape
  Experiment 10's free_shape task names. Experiment 10 allowed at most 40,972 nonzero parameters there; a decoded
  network is dense (43,014), the `_masked` networks keep only the padded parents' supports (40,966).
- **Theta.** `weightspacelabs/theta-3B` (revision `a1c6d97c`), `wsl-theta` 1.0.1, the conda environment `theta`;
  conditioning vectors for these shapes in [`lape/vectors.npz`](lape/vectors.npz). A first-layer unit has 600
  incoming weights and takes 3 tokens: 137 tokens at width 32, 265 at width 64.
- **Method** (`../exp12_theta_merge_diffusion/code/theta_merge.py`): A is padded into units 0-31, B into the last 32
  units; the padded parents and the all-zero network are encoded and their latents refined toward the network's own
  weights for 0, 10 and 100 steps; then `lat_mean`, `lat_slerp`, `lat_sum`, at width 32 `lat_matched_mean` and
  `lat_matched_slerp` (B's units first permuted by Experiment 10's weight matching), at width 64 `lat_stitch`, and
  each merge `_masked`, are decoded once. Round trips of each parent (`rt_A`, `rt_B`) and the same arithmetic on the
  weights (`w_mean`, `w_sum`, `w_matched_mean`) alongside. No data, no game, no forward pass of a parent.
- **Primary networks**, named before the run: `lat_slerp_r100` at width 32, `lat_stitch_masked_r100` at width 64.
- **Scoring** ([`code/score.py`](code/score.py)): Experiment 10's evaluator, unchanged (Experiment 5's: 1,000
  episodes per game, sticky actions 0.1). S1 Breakout >= 50 % of A's score and Asterix >= 50 % of B's; S2 the policy
  reacts to the state in both games (mean total-variation distance >= 0.05); success = S1 and S2; partial = S2 and
  both scores >= 10 % of the parent's. Experiment 10's S3 (provenance of an edit script) does not apply.
- **Frozen before the run:** [`FROZEN.md`](FROZEN.md) (18 files; verified after the runs). It states that the
  parents' reconstruction error had been seen and that a failure of every round trip was expected.

## Results

All 60 networks are in [`RESULTS.md`](RESULTS.md). The exact padded parents score exactly Experiment 10's 502.88 and
54.413, and `w_mean`, `w_matched_mean` and `w_sum` (width 64) are its `average`, `matched_average` and `stack_sum`
baselines ([`validation.log`](validation.log)).

| Width | Network | Breakout (% of A) | Asterix (% of B) | Input use TV: Breakout / Asterix | Rel. sq. error to its counterpart | Outcome |
|---|---|---|---|---|---|---|
| 32 | parent A / parent B (exact) | 502.9 (100) / 0.5 | 0.53 / 54.41 (100) | 0.639, 0.000 / 0.108, 0.233 | | (reference) |
| 32 | `rt_A_r0` / `rt_B_r0` | 0.51 / 0.51 | 0.53 / 0.60 | 0.000, 0.000 / 0.004, 0.061 | 0.73 / 0.76 | (reference) |
| 32 | `rt_A_r100` / `rt_B_r100` | 0.00 / 0.51 | 0.52 / 0.45 | 0.344, 0.655 / 0.107, 0.203 | 0.67 / 0.56 | (reference) |
| 32 | `w_mean` / `w_matched_mean` (weights) | 0.51 / 0.51 | 0.53 / 0.65 | 0.000, 0.068 / 0.000, 0.000 | | failure |
| 32 | `lat_mean_r100` | 0.00 | 0.50 | 0.131 / 0.045 | 0.86 | failure |
| 32 | **`lat_slerp_r100`** (primary) | **0.45 (0.1)** | **0.51 (0.9)** | 0.423 / 0.346 | 0.82 | **failure** |
| 32 | `lat_matched_mean_r100` | 0.00 | 0.51 | 0.000 / 0.000 | 0.77 | failure |
| 32 | `lat_matched_slerp_r100` | 0.00 | 0.51 | 0.000 / 0.000 | 0.75 | failure |
| 32 | `lat_sum_r100` | 0.51 | 0.51 | 0.000 / 0.000 | 0.86 | failure |
| 64 | `rt_A_r100` / `rt_B_r100` | 0.37 / 0.51 | 0.53 / 0.51 | 0.541, 0.563 / 0.000, 0.000 | 0.68 / 0.56 | (reference) |
| 64 | `w_sum` (weights; Experiment 10's `stack_sum`) | 0.51 | 14.46 (26.6) | 0.000 / 0.000 | | failure |
| 64 | `lat_mean_masked_r100` | 0.00 | 0.51 | 0.000 / 0.000 | 0.92 | failure |
| 64 | `lat_slerp_masked_r100` | 0.03 | 0.51 | 0.272 / 0.052 | 0.88 | failure |
| 64 | `lat_sum_masked_r100` | 0.00 | 0.51 | 0.000 / 0.000 | 0.81 | failure |
| 64 | **`lat_stitch_masked_r100`** (primary) | **0.00 (0.0)** | **0.51 (0.9)** | 0.000 / 0.000 | 0.72 | **failure** |

- **No network decoded by Theta plays either game.** Over all 51 of them (12 round trips, 39 merges) the best
  Breakout score is 0.51 and the best Asterix score 0.79, against 502.9 and 54.4 for the parents and 0.56 and 0.46
  for random play. A score of 0.00 in Breakout with episodes of 6 steps is a policy that never moves the paddle to
  the ball.
- **Theta does not reproduce the parents.** The relative squared error of a decoded parent to the parent is 0.73 (A)
  and 0.76 (B) from the encoder's latents and still 0.67 and 0.56 after 100 refinement steps, where the diffusion
  models of Experiment 12 reach 0.001-0.002. The decoded values stay small: at 100 steps the largest decoded weight
  of A's second layer is 190 where the parent has 1,000, and the largest decoded output bias of B is 300 where the
  parent has 1,000. These few large values carry most of the squared norm and the networks' logic (in B, output
  biases of -1,000 switch actions off).
- **The merges inherit that.** Their error to the weight-space counterpart is 0.72 to 0.92, close to that of the
  all-zero network (1.0). Several decoded networks do react to the state (input use above 0.05 in both games for 12
  of the 51), but not usefully.
- **Compared with Experiment 10:** Opus merged these two networks without loss in the free shape by copying both
  parents exactly and adding a game detector. A copy that is off by half the squared norm cannot play, whatever is
  done to the latents.

## What this does and does not show

It shows that Theta-3B's round trip does not preserve hand-written, sparse networks with weights up to 1,000; it
says nothing about merging in Theta's latent space, which is tested in Experiments 12 and 14 on trained networks.
Theta was trained on trained networks from Hugging Face; these two parents are far from them. The post-hoc
supplement of Experiments 12 and 14 (other rules for the zero latents and the shared tokens) was not run here,
because the parents' round trip already fails.

## Limits

Those of Experiment 12 (one checkpoint, one choice of tensor names, no text description, latents of the padded
window positions combined like the others). Not tried: more refinement steps than 100, or rescaling the parents
before encoding (a tanh network cannot be rescaled without changing its function).

## Files

```
README.md, RESULTS.md          this file; every network's row
FROZEN.md, FROZEN_HEADER.md    what was fixed before the run, with hashes
validation.log                 padded parents equal the parents; controls equal Experiment 10's baselines
lape/vectors.npz               the conditioning vectors for these shapes
networks/width_<H>/<name>.npz  every network (W1, b1, W2, b2, W3, b3); networks/width_<H>.json: errors, nonzero
                               counts, latent statistics, the refinement error at every step
eval/width_<H>/<name>.json     Experiment 10's evaluation (both games, input use) and the verdict
diagnostics.json               cosines and norms per network (after the runs)
theta_run.log, theta_console.log, score.log, diagnose.log
code/config.py, run_theta.py, score.py   this experiment's parents and widths, the run, the scoring
```

Run: in `code/`, `python run_theta.py lape`, then `python run_theta.py` (conda environment `theta`, about 25
minutes); `python score.py` with `<venvs>/minatar/bin/python` (about a minute on 40 cores: the episodes are short).

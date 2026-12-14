# Experiment 15: the loss barrier on the path between two networks in Theta's latent space, and how much retraining the midpoint needs

**The question.** Experiments 12 to 14 decoded one combination of two parents' Theta latents and found that it does
nothing useful. Here the whole path between the parents is measured, as in the linear mode connectivity literature:
how high is the loss barrier when one interpolates in Theta's latent space, compared with interpolating the weights
directly, and how many training steps does the network in the middle need to get back to the parents' level? Two
pairs: the two TinyShakespeare GPT-2s of Theus et al. 2025 (*Generalized Linear Mode Connectivity for
Transformers*), where their weight matching and their learned matching are the comparison, and the circle and
square diffusion models of Experiments 9 and 12.

**The result.** Theta's latent path has by far the highest barrier in both pairs, and its midpoint is no shortcut.
For the GPT-2 pair the decoded midpoint is at the level of a uniform guess, does not get back to the parents' loss
within 800 steps and ends worse than training from scratch. For the diffusion pair it retrains faster than a random
initialisation and slower than the plain average of the weights. Learned matching has no barrier and its midpoint
needs no retraining, but its alignment has to be trained first: 60 steps until its midpoint is at the parents' loss,
about as many as the plain weight average needs of retraining (70) and more than the weight-matching midpoint (10).

GPT-2 pair (test loss in nats per token; parents 5.113 and 5.133; a uniform guess over the vocabulary is 10.825):

| Path between the parents | Loss in the middle (at the start, for scratch) | Barrier | Retraining steps to the parents' test loss (3 seeds; median) | Lowest test loss while retraining |
|---|---|---|---|---|
| Learned matching (Theus et al.) | 5.067 | +0.000 | 0 / 0 / 0; **0**, after 60 / 60 / 60 steps of training its alignment | 5.043 |
| Weight matching (Theus et al.) | 5.229 | +0.106 | 10 / 10 / 10; **10** | 5.047 |
| Weight averaging, no alignment | 6.663 | +1.540 | 70 / 70 / 70; **70** | 5.046 |
| Theta latents, 100 refinement steps (primary) | 10.078 | +6.122 (at 0.3; +4.955 in the middle) | - / - / -; **not within 800** | 5.277 |
| Theta latents, 10 refinement steps | 10.487 | +5.365 | 325 / 325 / -; 325 | 5.118 |
| Theta latents, no refinement | 10.602 | +5.479 | 350 / - / -; not within 800 | 5.123 |
| Training from scratch | 10.849 | | 475 / 550 / 575; **550** | 5.113 |

The step counts of the three weight-space rows and the "not within 800" of the primary Theta row are robust; those
of training from scratch and of the 0- and 10-step Theta midpoints hang on about 0.01 nats (see "GPT-2 pair").

![GPT-2: loss along the paths and retraining](../figures/barrier_gpt2.png)

Diffusion pair (denoising loss on held-out circles and squares, mean of both; parents 0.1925 and 0.1915):

| Path between the parents | Loss in the middle (at the start, for scratch) | Barrier | Points on the path that draw both shapes | Retraining steps until the loss is within 2 % of training from scratch (3 seeds; added after the runs) |
|---|---|---|---|---|
| Weight matching (Git Re-Basin, Experiment 9's) | 0.207 | +0.015 | 0 of 11 | 300 / 300 / 300 |
| Weight averaging, no alignment | 0.231 | +0.039 | 0 of 11 | 1,000 / 1,000 / 1,000 |
| Theta latents, 100 refinement steps (primary) | 0.412 | +0.220 | 0 of 11 | 3,000 / 3,000 / 3,000 |
| Theta latents, no refinement | 1.384 | +1.192 | 0 of 11 | 10,000 / 10,000 / 10,000 |
| Training from scratch | 0.867 | | | 10,000 / 10,000 / 10,000 |

![Diffusion: loss along the paths and retraining](../figures/barrier_diffusion.png)

The measure fixed in advance for the diffusion pair (steps until the retrained network draws both shapes by
Experiment 9's criteria, and keeps doing so) separates nothing: 27 of 30 runs never reach it, training from scratch
included. The loss-based measure in the table was chosen after the runs, depends on its margin and does not say
that the network draws both shapes. See "Diffusion pair" below.

All numbers: [`RESULTS.md`](RESULTS.md) (written by [`code/summary.py`](code/summary.py) from the records).

## The setup

The plan was written down and hashed before the runs: [`FROZEN_HEADER.md`](FROZEN_HEADER.md),
[`FROZEN.md`](FROZEN.md) (44 files: the code, the parents, Theus et al.'s code and checkpoints, the cached data).

- **lambda** is the weight of parent A: lambda = 1 is A, lambda = 0 is B, 11 points 0, 0.1, ..., 1. The figures put A
  on the left.
- **Barrier** = the largest value over lambda of L(lambda) - [lambda L(A) + (1 - lambda) L(B)], with the exact
  parents' losses, also for paths whose ends are not the parents. `RESULTS.md` also has the barrier against a path's
  own ends.
- **Theta:** `weightspacelabs/theta-3B` (revision `a1c6d97c`), as in Experiment 12. A parent is encoded, its latents
  are refined toward its own weights for 0, 10 or 100 Adam steps (learning rate 0.05, the data-free refinement of
  Experiment 12), the two parents' latents are interpolated linearly token by token, and the result is decoded once.
  Primary path fixed in advance: 100 refinement steps (`lat_lerp_r100`).
- **Other Theta paths:** spherical interpolation (`lat_slerp_r100`); "exact end points" (`lat_lerp_delta_r*`): the
  weight interpolation plus [decode(z_lambda) - lambda decode(z_A) - (1 - lambda) decode(z_B)], so that the ends are
  the parents exactly and only the curvature of the decoder is left; for the diffusion pair also the path after
  matching B's units to A's (`lat_matched_lerp_r100`).

**GPT-2 pair.** The parents are Theus et al.'s `gpt2_tinyshakespeare_seed{0,1}_nembd256` (6 layers, 4 heads, width
256, 30,536,192 weights; A = seed 0). Their repository is read, nothing is written into it. `vanilla`,
`weight_matching` and `learned_matching` come from their `merger.py` with their trained merger; the three curves
agree with the ones stored in their repository within 2e-6 ([`gpt2/weight_paths.log`](gpt2/weight_paths.log)).
Their merger re-parametrizes the network (RMSNorm for LayerNorm, attention heads of dimension 257); the midpoints of
the two matched paths are written out as ordinary networks in that form (35,293,256 weights; logits agree with the
merger within 6e-6) and retrained in it. For Theta a GPT-2 is 119,282 tokens in 59 windows; 100 refinement steps
for both parents took about 3 3/4 hours on one GPU ([`gpt2/theta_run.log`](gpt2/theta_run.log)).

Retraining the lambda = 0.5 network: on TinyShakespeare's training split, batch 32, AdamW, weight decay 0.01,
gradient clipping at 1, 800 steps, 3 seeds, test loss every 10 steps up to 100 and every 25 after. Protocol `recipe`
(primary) is the parents' schedule (peak learning rate 3e-4, 185 warm-up steps, cosine over 3,700 steps); protocol
`finetune` is a constant 1e-4. Primary number fixed in advance: the first evaluated step with test loss at or below
the parents' mean (5.1228), protocol `recipe`, median of the seeds.

**Diffusion pair.** Experiment 2's circle model A and square model B (ReLU MLPs 160 -> 64 -> 64 -> 144), the
permutation of Experiment 9 for the matched paths. The parents' training images are not released, so the data are
the parents' own samples (20,000 for training and 5,000 held out per shape, kept if Experiment 9's classifier
accepts them; [`ddpm/data.json`](ddpm/data.json)). Every network on every path is scored by the held-out denoising
loss and by Experiment 9's evaluator (1,000 samples; success = at least 25 % circles, 25 % squares, 80 % together,
no collapse). Retraining the midpoint: Adam, learning rate 1e-3, batch 256 circles + 256 squares, 40,000 steps,
3 seeds, checkpoints at 0, 30, 100, 300, 1k, 3k, 10k, 20k, 40k.

## Results

### GPT-2 pair

Test loss along each path ([`gpt2/curves_weights.json`](gpt2/curves_weights.json),
[`gpt2/curves_theta.json`](gpt2/curves_theta.json)):

| Path | B (0.0) | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | A (1.0) | Barrier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `vanilla` | 5.133 | 5.113 | 5.294 | 5.698 | 6.263 | 6.663 | 6.344 | 5.761 | 5.329 | 5.118 | 5.113 | +1.540 |
| `weight_matching` | 5.133 | 5.103 | 5.103 | 5.140 | 5.198 | 5.229 | 5.196 | 5.132 | 5.091 | 5.088 | 5.113 | +0.106 |
| `learned_matching` | 5.133 | 5.092 | 5.066 | 5.058 | 5.063 | 5.067 | 5.060 | 5.053 | 5.059 | 5.080 | 5.113 | +0.000 |
| `lat_lerp_r0` | 9.253 | 9.523 | 9.962 | 10.228 | 10.584 | 10.602 | 10.392 | 10.092 | 10.243 | 10.185 | 10.048 | +5.479 |
| `lat_lerp_r10` | 6.719 | 6.641 | 7.157 | 9.979 | 10.445 | 10.487 | 10.288 | 9.857 | 8.308 | 7.500 | 7.332 | +5.365 |
| `lat_lerp_r100` | 5.443 | 5.505 | 7.478 | 11.249 | 9.550 | 10.078 | 9.749 | 8.172 | 6.063 | 5.459 | 5.446 | +6.122 |
| `lat_slerp_r100` | 5.443 | 5.673 | 7.006 | 8.818 | 10.197 | 10.359 | 10.003 | 8.755 | 6.883 | 5.684 | 5.446 | +5.236 |
| `lat_lerp_delta_r0` | 5.133 | 5.152 | 5.321 | 6.199 | 7.900 | 8.601 | 7.996 | 6.402 | 5.350 | 5.151 | 5.113 | +3.479 |
| `lat_lerp_delta_r10` | 5.133 | 5.146 | 5.332 | 6.510 | 8.796 | 9.664 | 8.924 | 7.263 | 5.577 | 5.162 | 5.113 | +4.541 |
| `lat_lerp_delta_r100` | 5.133 | 5.194 | 7.515 | 11.644 | 10.391 | 9.926 | 9.742 | 7.819 | 5.589 | 5.238 | 5.113 | +6.518 |

- **Theta does not reproduce the parents.** Decoding parent A's own latents gives test loss 10.05 without
  refinement (relative squared error of the weights 0.24), 7.33 after 10 steps (0.13) and 5.45 after 100 steps
  (0.083); parent B 9.25, 6.72 and 5.44. The Theta path therefore starts and ends 0.31 to 0.33 nats above the
  parents even at 100 steps.
- **In the middle the decoded network is at the level of a uniform guess** (10.60, 10.49 and 10.08 at 0, 10 and 100
  steps, against 10.83). Refinement lowers the ends by 4 to 5 nats and the middle by 0.5. The barrier against the
  exact parents is therefore about the same at every level (+5.5, +5.4, +6.1), and the barrier against the path's
  own ends grows with refinement (+1.0, +3.5, +5.8). The +6.1 of the 100-step path is a single point at lambda =
  0.3 (11.25, above the uniform guess); in the middle its gap is +4.96.
- **The decoder is far from linear between the two parents.** With exact end points (`lat_lerp_delta`) the barrier
  is +3.5 to +6.5: the decoded midpoint is not near the average of the two decoded parents. At 100 steps the
  relative squared distance of the decoded midpoint from the weight average is 2.4, and its weights are larger (RMS
  0.040 against 0.023 for the weight average and 0.031 for a parent; one bias tensor 10 times larger). These
  whole-network numbers are dominated by the two vocabulary tables (84 % of the weights; most tokens never occur in
  TinyShakespeare): for the transformer blocks alone the round-trip error is 0.050 and the midpoint's distance
  0.40. The two parents' latents are nearly orthogonal (cosine 0.05).
- **The weight-space paths are Theus et al.'s**: +1.540 without alignment, +0.106 with weight matching, none with
  learned matching, whose middle (5.067) is below both parents.

Retraining the midpoint, protocol `recipe` ([`gpt2/retrain/`](gpt2/retrain)):

| Start | Test loss at start | Steps to the parents' test loss (3 seeds) | Median | Lowest test loss (mean of seeds) | at step |
|---|---|---|---|---|---|
| `scratch` | 10.849 | 475 / 550 / 575 | 550 | 5.113 | 550 / 550 / 575 |
| `parent_A` | 5.113 | 0 / 0 / 0 | 0 | 5.112 | 20 / 20 / 20 |
| `vanilla_mid` | 6.663 | 70 / 70 / 70 | 70 | 5.046 | 175 / 175 / 150 |
| `weight_matching_mid` | 5.229 | 10 / 10 / 10 | 10 | 5.047 | 50 / 50 / 40 |
| `learned_matching_mid` | 5.067 | 0 / 0 / 0 | 0 | 5.043 | 30 / 50 / 30 |
| `rt_A_r100` (A through Theta, no merge) | 5.446 | 30 / 20 / 30 | 30 | 5.076 | 60 / 70 / 70 |
| `lat_lerp_r0_mid` | 10.602 | 350 / - / - | not reached | 5.123 | 350 / 400 / 350 |
| `lat_lerp_r10_mid` | 10.487 | 325 / 325 / - | 325 | 5.118 | 325 / 325 / 350 |
| `lat_lerp_r100_mid` | 10.078 | - / - / - | not reached | 5.277 | 300 / 175 / 250 |
| `lat_slerp_r100_mid` | 10.359 | - / - / - | not reached | 5.168 | 350 / 425 / 325 |
| `lat_lerp_delta_r100_mid` | 9.926 | - / - / - | not reached | 5.268 | 275 / 175 / 250 |

- **Training from scratch reaches the parents' test loss after 475 to 575 steps**; the parents' own best
  checkpoints are steps 550 (A) and 600 (B), so the retraining loop reproduces their training.
- **The better the alignment, the less retraining**: 70 steps without alignment, 10 with weight matching, 0 with
  learned matching. All three then reach about the same loss, 5.04 to 5.05, below either parent and below training
  from scratch (5.11). Alignment buys steps, not a better end point.
- **Theta's primary midpoint is worse than a random initialisation.** The 100-step midpoint never reaches the
  parents' level in 800 steps; its best loss (5.27 to 5.28 in every seed and under both protocols) is 0.15 above
  what training from scratch reaches (5.10 to 5.12).
- **The 0- and 10-step midpoints end where training from scratch ends, somewhat earlier.** They fall faster than a
  random initialisation at first. Whether they "reach the parents' level" is decided by about 0.01 nats, because
  they and training from scratch all bottom out at 5.10 to 5.13, right at the threshold of 5.1228 (the test split
  has 17,850 predicted tokens). Two of the three runs counted as "not reached" miss by 0.0007 nats. With another
  threshold:

  | Threshold (test loss) | `scratch` | `lat_lerp_r0_mid` | `lat_lerp_r10_mid` |
  |---|---|---|---|
  | The parents' mean, 5.1228 (fixed in advance) | 475 / 550 / 575 | 350 / - / - | 325 / 325 / - |
  | Parent B, 5.1327 | 475 / 500 / 550 | 350 / 350 / 350 | 275 / 300 / 300 |
  | Parent A, 5.1129 | 550 / - / - | - / - / - | - / 325 / - |

  The weight-space rows change by at most one evaluation step under these thresholds, and the 100-step, spherical
  and exact-end-point midpoints stay 0.04 to 0.16 above all of them.
- **Theta's reconstruction error alone costs 20 to 30 steps** under the parents' recipe: parent A after a round
  trip through Theta (100 steps, no merge) needs more retraining than the weight-matching midpoint (10).
- With a constant learning rate of 1e-4 (protocol `finetune`) the weight-space order is the same: learned matching
  0, weight matching 10 to 20, weight averaging 40 to 50 steps. Theta's 100-step midpoint and training from scratch
  do not get there in 800 steps. Two things differ: the round trip of A needs 10 steps, no more than the
  weight-matching midpoint, and the 0-step midpoint gets there (525 / 575 / 575) while the 10-step one mostly does
  not (475 / - / -), the reverse of the parents' recipe.
- The small step counts under the parents' recipe lie inside its warm-up, which restarts the learning rate at 0
  (1.6e-5 at step 10, 1.1e-4 at step 70). They measure steps under that schedule, not the least number of steps
  possible: weight averaging needs 70 steps there and 40 to 50 at a constant 1e-4.

**The training steps of learned matching itself (added after the runs).** The 0 retraining steps of the
learned-matching midpoint leave out that its alignment is trained on the training split first; the stored merger is
the checkpoint of step 250 of a 370-step run. To count those steps, [`code/gpt2_learned_steps.py`](code/gpt2_learned_steps.py)
repeats Theus et al.'s alignment training with their settings (batch 32, AdamW 3e-4, 19 warm-up steps, cosine over
370 steps, interpolation coefficient drawn from [0.4, 0.6]) and records the midpoint's test loss as it trains, for
3 seeds. Seed 42 is their run: its logged training and validation losses agree with the ones stored in their
repository within 0.0006, and its midpoint at step 250 has test loss 5.0666 (stored merger: 5.0669).

| Alignment steps | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 80 | 100 | 150 | 250 | 370 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Midpoint test loss (seed 42) | 5.229 | 5.214 | 5.184 | 5.160 | 5.141 | 5.127 | 5.116 | 5.101 | 5.090 | 5.075 | 5.067 | 5.065 |

- **Learned matching needs 60 steps of alignment training** before its midpoint is at the parents' mean test loss
  (60 / 60 / 60; it starts from weight matching, 5.229). Panel d of the figure shows these steps next to the
  retraining steps, and panel c the curve.
- **Counted in training steps to the parents' loss, learned matching is not cheaper than retraining**: weight
  matching plus 10 steps of retraining gets there sooner, plain weight averaging plus 70 steps about as soon. The
  retrained midpoints also end lower (5.04 to 5.05 after 40 to 175 steps) than the learned-matching midpoint
  (5.065 after 370 steps).
- **The two are not the same thing.** Alignment training changes only the alignment (orthogonal maps and
  permutations); the result is still a straight line between the two aligned parents, which is the statement about
  mode connectivity. Retraining moves all weights of one network and says nothing about a path. The schedules also
  differ (19 warm-up steps for the alignment, 185 for retraining), so 60 against 10 is a count under each method's
  own recipe, not a controlled comparison of speed. One alignment step takes 0.20 s.
- Theta's own cost is not in panel d either: no data and no gradient steps on the task, but 100 refinement steps
  for both parents took about 3 3/4 GPU hours. Weight matching uses no text, only which tokens occur in the training
  split (it matches the embeddings of those tokens), and takes seconds.

### Diffusion pair

Joint loss and shapes along each path are in [`RESULTS.md`](RESULTS.md) and [`ddpm/curves.json`](ddpm/curves.json).

- **No point on any path draws both shapes**, in weight space or in latent space (0 successes among 11 paths x 11
  points). On all nine Theta paths every network from 0.2 to 0.8 draws neither shape (0 of 1,000 samples); the
  matched weight path keeps a parent's shape further in (64 % squares at 0.2, 29 % at 0.3).
- **The barrier in the loss**: +0.015 after matching units, +0.039 without, +0.220 on the Theta path at 100
  refinement steps, +0.209 at 10, +1.192 without refinement. Matching B's units to A's before encoding does not
  help Theta (+0.216), nor does spherical interpolation (+0.216) or exact end points (+0.220).
- Here Theta reproduces the parents at 100 steps (loss 0.192 and 0.193, 98 and 99 % of the right shape), so the
  barrier is the path's and not the reconstruction's.

Retraining the midpoint ([`ddpm/retrain.json`](ddpm/retrain.json)), joint loss, median of 3 seeds:

| Start | 0 | 30 | 100 | 300 | 1,000 | 3,000 | 10,000 | 20,000 | 40,000 |
|---|---|---|---|---|---|---|---|---|---|
| `scratch` | 0.867 | 0.363 | 0.251 | 0.218 | 0.198 | 0.190 | 0.185 | 0.184 | 0.183 |
| `parent_A` | 0.193 | 0.188 | 0.187 | 0.186 | 0.185 | 0.185 | 0.184 | 0.183 | 0.183 |
| `parent_B` | 0.192 | 0.187 | 0.186 | 0.186 | 0.185 | 0.184 | 0.184 | 0.184 | 0.183 |
| `w_lerp_mid` | 0.231 | 0.197 | 0.192 | 0.189 | 0.186 | 0.185 | 0.184 | 0.183 | 0.183 |
| `w_matched_lerp_mid` | 0.207 | 0.190 | 0.188 | 0.187 | 0.186 | 0.185 | 0.184 | 0.183 | 0.183 |
| `lat_lerp_r0_mid` | 1.384 | 0.383 | 0.259 | 0.215 | 0.196 | 0.189 | 0.185 | 0.184 | 0.184 |
| `lat_lerp_r100_mid` | 0.412 | 0.248 | 0.208 | 0.195 | 0.189 | 0.186 | 0.184 | 0.183 | 0.183 |
| `lat_slerp_r100_mid` | 0.408 | 0.253 | 0.210 | 0.196 | 0.189 | 0.186 | 0.184 | 0.184 | 0.183 |
| `lat_matched_lerp_r100_mid` | 0.408 | 0.238 | 0.202 | 0.192 | 0.187 | 0.185 | 0.184 | 0.183 | 0.183 |
| `lat_lerp_delta_r100_mid` | 0.412 | 0.248 | 0.208 | 0.195 | 0.189 | 0.186 | 0.184 | 0.183 | 0.183 |

- **The measure fixed in advance does not separate the starts.** After 40,000 steps on both shapes the networks
  draw 11 to 31 % circles and 51 to 75 % squares, whatever they started from: the 25 % threshold for circles sits in
  the middle of where this training recipe ends. Lasting success is reached by 3 of 30 runs, each only at the last
  checkpoint (one from scratch, two from Theta midpoints), and by none of the 6 runs that start from a parent. Four
  more final networks meet the three share thresholds and fail on variety (their circles are too alike). By that
  measure every start, training from scratch included, is "not reached".
- **By the loss (added after the runs)**, the first checkpoint from which the loss stays within 2 % of the
  from-scratch networks' final loss (0.1833): a parent 100 steps, the matched weight midpoint 300, the weight
  midpoint 1,000, Theta's 100-step midpoint 3,000, Theta's unrefined midpoint and a random initialisation 10,000.
  The three seeds agree for every start but one (parent B: 100 / 30 / 100). The checkpoints are a factor of about 3
  apart, so each number is exact only to that factor.
- **The order holds, the factors depend on the margin.** At every checkpoint up to 3,000 steps the median loss is
  ordered matched weights < weight averaging < Theta's 100-step midpoint < training from scratch (table above). The
  step counts for other margins (median of 3 seeds):

  | Margin | a parent | `w_matched_lerp_mid` | `w_lerp_mid` | `lat_lerp_r100_mid` | `lat_lerp_r0_mid` | `scratch` |
  |---|---|---|---|---|---|---|
  | 1 % | 1,000 | 3,000 | 3,000 | 10,000 | 20,000 | 10,000 |
  | 1.5 % | 300 | 1,000 | 3,000 | 3,000 | 10,000 | 10,000 |
  | 2 % | 100 | 300 | 1,000 | 3,000 | 10,000 | 10,000 |
  | 3 % | 30 | 100 | 300 | 1,000 | 10,000 | 10,000 |

  At 1 % Theta's 100-step midpoint ties training from scratch, at 1.5 % it ties weight averaging. It is never
  ahead of weight averaging and never behind training from scratch.
- **This measure is about the loss, not about the task.** A parent's own loss is only 4.5 to 5 % above the
  reference, and parent B is "within 2 %" after 100 steps while it still draws no circles (0.0 to 0.2 % at steps 100
  and 300).

## Independent review

A second agent without the author's context recomputed every number in this file from the records, traced lambda
through Theus et al.'s merger, the Theta paths and the figures, and read the retraining code against their
`train.py`. All numbers and the orientation held, and it found no bug that changes a conclusion. It found one wrong
fact (parent B's best checkpoint is step 600, not 550) and sentences that said more than the records support: that
Theta's midpoint needs "about as much training as a random initialisation", that refinement "leaves the middle where
it is", that the order under the constant learning rate "is the same", and the step counts that hang on 0.01 nats or
on the 2 % margin. These are corrected above, and the threshold and margin tables come from its checks, recomputed.

## Limits

- One pair of parents per task and 3 retraining seeds. The seeds agree closely for the weight-space midpoints and
  for the diffusion pair; for training from scratch and the 0- and 10-step Theta midpoints of GPT-2 the step count
  hangs on about 0.01 nats of test loss (see above).
- Not every midpoint was retrained: for GPT-2 not the exact-end-point midpoints at 0 and 10 steps, for the
  diffusion pair not `lat_lerp_r10`, `lat_lerp_delta_r0`, `lat_lerp_delta_r10` and `lat_matched_lerp_delta_r100`
  (the lists of starts were part of the frozen code).
- The GPT-2 threshold is on the test loss, and "lowest test loss" is the minimum over the evaluated steps of that
  same test loss, so it is optimistic. The validation loss was recorded too (`RESULTS.md`); it would be biased
  toward the parents, which were selected on it (the learned-matching midpoint has validation loss 4.639 against the
  parents' 4.583 although its test loss is lower).
- TinyShakespeare is small: the parents' best checkpoints are steps 550 and 600 and every retraining run overfits
  within the 800 steps (panel c of the figure rises again).
- The two matched GPT-2 midpoints are retrained in Theus et al.'s re-parametrized network (35.3M weights), the
  others in the plain GPT-2 (30.5M). No parent was retrained in the re-parametrized form, so what that form alone
  does to the step counts is not measured.
- Theta is applied to the raw, unaligned GPT-2s. Encoding the matched pair was not tried for GPT-2; for the
  diffusion pair it was, and changed nothing.
- 100 refinement steps do not make Theta reproduce a GPT-2 (loss 5.45 against 5.11). More steps were not run. From
  0 to 100 steps the ends fall by 4 to 5 nats and the middle by 0.5, and with exact end points the middle rises
  (8.60, 9.66, 9.93), so I expect the middle to stay high, but that is an extrapolation.
- The diffusion data are samples of the parents themselves, and the diffusion training recipe (learning rate,
  batch, steps) is my choice; trained on circles alone from scratch it gives 96.2 % circles
  ([`ddpm/recipe_validation.json`](ddpm/recipe_validation.json); parent A 99.0 %).
- The loss-based retraining measure for the diffusion pair and its 2 % margin were chosen after seeing the curves.
- The count of learned matching's alignment steps was added after the runs and after the independent review, and
  was not reviewed. The diffusion pair has no learned matching.
- The retraining loop for GPT-2 is a reimplementation of their Trainer settings, not their script (same schedule,
  optimizer and clipping; it drops the last partial batch of an epoch, 36 steps per epoch against their 37). Its
  docstring says the parents' best checkpoint is step 550; that is parent A's, B's is 600.
- `code/freeze.py` was changed after the freeze: its `verify` could not read `FROZEN.md` because the plan in the
  header has tables of its own. The other 43 frozen files are unchanged.

**Follow-up.** [Experiment 16](../exp16_merge_data_needed/README.md) reads the GPT-2 records of this experiment as
training data consumed (with learned matching's alignment training charged), and adds a pair of GPT-2s from two
corpora and the two TinyImageNet ViTs.

## Files

| File | What it is |
|---|---|
| `FROZEN_HEADER.md`, `FROZEN.md` | The plan and the hashes, written before the runs. |
| `RESULTS.md` | Every table, written by `code/summary.py`. |
| `code/paths.py`, `gpt2_data.py`, `gpt2_common.py` | Locations, the tokenized splits, loading and scoring a GPT-2. |
| `code/gpt2_weight_paths.py` | Theus et al.'s three paths, and their midpoints written out as networks. |
| `code/theta_big.py`, `gpt2_theta.py` | Theta on a model of many windows; the latent paths of the GPT-2 pair. |
| `code/gpt2_retrain.py` | Retraining the GPT-2 midpoints. |
| `code/gpt2_learned_steps.py`, `gpt2/learned_steps.json`, `gpt2/learned_steps.log` | Added after the runs: Theus et al.'s alignment training repeated, with the midpoint's loss per step. |
| `code/ddpm_common.py`, `ddpm_theta.py`, `ddpm_score.py`, `ddpm_retrain.py` | The same for the diffusion pair. |
| `code/summary.py`, `../figures/barrier.py` | Tables and figures (not frozen). |
| `gpt2/curves_weights.json`, `gpt2/curves_theta.json` | Loss at every point of every path. |
| `gpt2/retrain/<start>.json` | Every retraining curve, per protocol and seed. |
| `gpt2/*.log` | Logs of the runs. |
| `ddpm/networks/`, `ddpm/networks.json` | The 121 networks on the diffusion paths and how they were made. |
| `ddpm/curves.json`, `ddpm/retrain.json`, `ddpm/retrained/` | Scores along the paths, retraining curves, retrained networks. |
| `lape/gpt2_vectors.npz` | Theta's conditioning vectors for the GPT-2 tensors. |

Not included: the GPT-2 checkpoints and Theus et al.'s code (their repository), the decoded GPT-2 networks and
latents (120 MB each, kept in a local cache), Theta itself.

To rebuild the tables and figures: `python code/summary.py > RESULTS.md` and `python ../figures/barrier.py`.

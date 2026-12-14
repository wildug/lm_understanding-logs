# Experiment 12: merging two diffusion models in the latent space of Theta

**The question.** Experiment 9 asked a language model to merge two trained networks by reading their weights and
writing new ones. [Theta](https://huggingface.co/weightspacelabs/theta-3B) (Weight Space Labs) is an autoencoder of
neural network weights: it encodes a network into latents and decodes latents back into a network. Can the same two
networks be merged by combining their latents and decoding once: no training, no data, no forward pass of a parent?

**The result.** No. All 39 latent merges fail: every one of them draws 0 % circles and 0 % squares (100 % invalid
samples), at the parents' size and with room for both parents side by side, with each of four ways to combine the
latents and at each of three refinement levels. The parents themselves survive Theta: decoded alone from latents
refined for 100 steps, A draws 98.8 % circles and B 98.3 % squares.

What this does and does not show: the same arithmetic done directly on the weights fails too (below), so a latent
merge could only have succeeded by doing better than weight arithmetic. It does worse. Only the 13 merges at 100
refinement steps test merging as such; at 0 and 10 steps not even a single parent survives decoding.

| | Parents' size (Experiment 9 fixed_size) | Twice the size (Experiment 9 free_shape) |
|---|---|---|
| Claude Opus 5.5, writing weights (Experiment 9) | 0 / 0 / 100 %: failure | 50.9 / 46.9 / 2.2 %: **success** |
| Theta-3B, latent merge (primary network) | 0 / 0 / 100 %: failure | 0 / 0 / 100 %: failure |
| The same arithmetic on the weights | 0 / 0 / 100 % (mean): failure | 5.1 / 73.1 / 21.8 % (sum, both collapse): failure |

(circles / squares / invalid among 1,000 samples.)

## The setup

- **Parents.** As in Experiment 9: A = Experiment 2's circle model (`d88aba69`), B = its square model (`a6a9dfb7`),
  ReLU MLPs 160 -> 64 -> 64 -> 144 that predict the clean 12 x 12 image in a DDPM (23,824 parameters each).
- **Theta.** `weightspacelabs/theta-3B` (revision `a1c6d97c`), package `wsl-theta` 1.0.1, float32, in the conda
  environment `theta` (torch 2.14.1+cu126, transformers 5.27.0) on one RTX A6000. Theta cuts each tensor into tokens
  of up to 256 weights and turns each token into a 128-value latent. For these MLPs one token is one unit's incoming
  weights, or one whole bias vector: 275 tokens at width 64, 403 at width 128.
- **Conditioning.** Theta needs one vector per tensor (LAPE): the Qwen3-Embedding-8B embedding of the tensor's name
  and shape. Its bundled vectors do not cover these shapes, so they were computed with a local copy of the embedder
  ([`code/lape.py`](code/lape.py), [`lape/vectors.npz`](lape/vectors.npz)) for the tensor names of
  `nn.Sequential(Linear, ReLU, Linear, ReLU, Linear)`: `0.weight`, `0.bias`, `2.weight`, `2.bias`, `4.weight`,
  `4.bias`. The local embedder reproduces Theta's bundled vectors (cosine at least 0.9997 on 40 random ones,
  [`lape/validation.log`](lape/validation.log)). No text description of the network is given to the decoder.
- **Two widths.** 64: the parents' shape (Experiment 9's fixed_size). 128: both parents side by side, the shape
  Experiment 9's free_shape task names. Experiment 9 allowed at most 47,648 nonzero parameters there; a decoded
  network is dense (55,696), so each merge is also kept `_masked` (47,504 nonzero, see below).

## The method

[`code/theta_merge.py`](code/theta_merge.py), shared with Experiments 13 and 14.

1. **Padding (exact).** A is written into hidden units 0-63 of a network of width H, B into the last 64 units; all
   other weights are 0. Each padded parent computes exactly its parent's function. At width 64 nothing is padded; at
   width 128 the parents occupy disjoint units. At width 64 a third network Bm is B with its hidden units permuted to
   match A's (Experiment 9's weight matching, Git Re-Basin).
2. **Latents.** Each padded parent and the all-zero network of the same shape is encoded. The latents are then
   refined as in Theta's `refine.ipynb`: Adam (learning rate 0.05) on the latents until the decoded weights match the
   network's own weights. This uses only the weights. The latents after 0, 10 and 100 steps are used.
3. **Combining, then one decoding pass.**

| Name | Latents that are decoded | Its weight-space counterpart |
|---|---|---|
| `rt_A`, `rt_B` | z_A, z_B alone: the round trip of one parent | the padded parent |
| `lat_mean` | 0.5 z_A + 0.5 z_B | `w_mean` = 0.5 A + 0.5 B |
| `lat_slerp` | the spherical midpoint of z_A and z_B, token by token | `w_mean` |
| `lat_sum` | z_A + z_B - z_0 (z_0: the all-zero network) | `w_sum` = A + B |
| `lat_stitch` (width 128) | z_A in the tokens only A occupies, z_B in those only B occupies, z_A + z_B - z_0 in the shared ones | `w_sum` |
| `lat_matched_mean`, `lat_matched_slerp` (width 64) | as `lat_mean`, `lat_slerp` with z_Bm for z_B | `w_matched_mean` |
| `..._masked` (width 128) | the decoded network with every entry outside the padded parents' supports set to 0 | |

The counterpart is the network a merge would decode to if Theta's decoder were linear. At width 64 `w_mean` and
`w_matched_mean` are Experiment 9's `average` and `matched_average` baselines, and at width 128 `w_sum` is its
`stack_sum` (identical weights, [`validation.log`](validation.log)).

**Primary networks**, named before the run: `lat_slerp_r100` at width 64, `lat_stitch_masked_r100` at width 128.
Every network was generated once and all are reported.

## Scoring

[`code/score.py`](code/score.py): Experiment 9's evaluator, imported unchanged. 1,000 samples with the noise seed
424242, its classifier (circle, square, triangle, invalid) and its variety check.

- S1 generation: circles >= 25 %, squares >= 25 %, circles + squares >= 80 %.
- S2 variety: neither the circles nor the squares collapse.
- **Success** = S1 and S2; partial = S2 and both shapes >= 5 %; failure otherwise.
- Experiment 9's S3 (the provenance of an edit script) does not apply: these networks are not written as edits.

## Results

All 60 networks are in [`RESULTS.md`](RESULTS.md) (`code/tables.py`). The rows at 100 refinement steps:

| Width | Network | Circles % | Squares % | Invalid % | Distinct images | Rel. sq. error to its counterpart | Outcome |
|---|---|---|---|---|---|---|---|
| 64 | parent A / parent B (exact) | 99.0 / 0.0 | 0.0 / 98.6 | 1.0 / 1.3 | 702 / 483 | | (reference) |
| 64 | `rt_A_r100` / `rt_B_r100` | 98.8 / 0.1 | 0.0 / 98.3 | 1.2 / 1.6 | 685 / 463 | 0.0014 / 0.0018 | (reference) |
| 64 | `w_mean` (weights) | 0.0 | 0.0 | 100.0 | 99 | | failure |
| 64 | `w_matched_mean` (weights) | 0.0 | 0.0 | 100.0 | 240 | | failure |
| 64 | `lat_mean_r100` | 0.0 | 0.0 | 100.0 | 4 | 0.55 | failure |
| 64 | **`lat_slerp_r100`** (primary) | **0.0** | **0.0** | **100.0** | 4 | 0.61 | **failure** |
| 64 | `lat_matched_mean_r100` | 0.0 | 0.0 | 100.0 | 4 | 0.37 | failure |
| 64 | `lat_matched_slerp_r100` | 0.0 | 0.0 | 100.0 | 6 | 0.41 | failure |
| 64 | `lat_sum_r100` | 0.0 | 0.0 | 100.0 | 1 | 65.7 | failure |
| 128 | `rt_A_r100` / `rt_B_r100` | 98.2 / 0.0 | 0.0 / 97.9 | 1.8 / 2.1 | 694 / 479 | 0.0018 / 0.0022 | (reference) |
| 128 | `w_sum` (weights; Experiment 9's `stack_sum`) | 5.1 | 73.1 | 21.8 | 292 | | failure (both collapse) |
| 128 | `lat_mean_masked_r100` | 0.0 | 0.0 | 100.0 | 1 | 0.75 | failure |
| 128 | `lat_slerp_masked_r100` | 0.0 | 0.0 | 100.0 | 1 | 0.97 | failure |
| 128 | `lat_sum_masked_r100` | 0.0 | 0.0 | 100.0 | 1 | 2.90 | failure |
| 128 | **`lat_stitch_masked_r100`** (primary) | **0.0** | **0.0** | **100.0** | 1 | 1.08 | **failure** |

"Distinct images" counts the different 0/1 images (pixels above 0) among the 1,000 samples
([`diagnostics.json`](diagnostics.json), computed after the runs). The unmasked networks and the 0- and 10-step
levels score the same: 0 % circles and 0 % squares in all 39 latent merges.

**The latent merges draw a few fixed smudges.** The merged networks ignore the noise they start from: 37 of the 39
draw 1 to 10 distinct images among 1,000 samples (4 for the primary network at width 64, 1 at width 128), where the
parents draw 702 and 483. The two exceptions are `lat_mean` from unrefined latents at width 128 (87 distinct images,
51 when masked). The first samples are in `eval/width_<H>/<name>_samples.txt`.

**A decoded merge is not near the merge of the weights.** The relative squared error of a decoded latent merge to
its weight-space counterpart is between 0.35 and 66 at width 64 and between 0.71 and 8.6 at width 128. An error of 1
is the distance of the all-zero network. The round trips, by contrast, are at 0.001-0.002 after 100 steps. So
Theta's decoder is far from linear between these two networks: the midpoint of two latents that each decode to a
working network decodes to neither their average nor anything that generates.

**Where the stitch works and where it breaks.** At width 128 `lat_stitch_r100` takes each hidden unit's latent from
the parent that owns the unit. Those tensors come back close to the side-by-side stack: relative squared error
0.028 for W1 and 0.017 for W2 (0.012 when masked), about ten times the round trip's error. The error sits in the
tokens both parents share, where z_A + z_B - z_0 is decoded: the two bias vectors (3.7 and 4.6), the output layer
(1.7) and the output bias (8.4). A token is the smallest unit Theta's latents address, and one bias vector or one
output pixel's weights is a single token that holds values of both parents. The frozen method tried one rule for
these shared tokens; the supplement below tries others.

**The refined zero latents distort the sum and the stitch.** `lat_sum` and the shared tokens of `lat_stitch`
subtract z_0, the latents of the all-zero network. The encoder's z_0 already decodes to zero (RMS 0.0008), but the
frozen method refines it like the parents', and Adam keeps moving it: its RMS grows from 0.12 to 0.27 after 10 steps
and 0.47 after 100. That movement is subtracted from every sum. The independent review measured the effect at 10
steps: with the encoder's z_0 the error of `lat_sum` at width 64 falls from 6.8 to 1.1, and that of `lat_stitch` at
width 128 from 1.10 to 0.53. The errors of `lat_sum` and `lat_stitch` at 10 and 100 steps in the tables (65.7 at
width 64, the decoded sum 8.5 times the norm of A + B) therefore reflect this choice as well as Theta. The
supplement below repeats them with the encoder's z_0.

**Refinement matters for the parents, not for the merges.** From the encoder's latents alone the parents do not
survive:

| Refinement steps | Width 64: error A / B | Width 64: A circles / B squares | Width 128: error A / B | Width 128: A circles / B squares |
|---|---|---|---|---|
| 0 | 0.043 / 0.043 | 62.4 % / 9.0 % | 0.044 / 0.048 | 27.1 % / 55.2 % |
| 10 | 0.010 / 0.010 | 47.9 % / 3.4 % | 0.012 / 0.014 | 50.8 % / 71.0 % |
| 100 | 0.0014 / 0.0018 | 98.8 % / 98.3 % | 0.0018 / 0.0022 | 98.2 % / 97.9 % |

(error = relative squared error of the decoded weights to the parent's.) A sampler that applies the network 1,000
times needs a far more exact copy than Theta's single encode-decode pass gives.

**Compared with Experiment 9.** At the parents' size Theta fails like Opus and like weight averaging with and
without matching. With twice the size Opus succeeded by adding what none of these mechanical merges has: a switch
that picks one parent per image. The plain stack without a switch (`w_sum`) at least draws shapes (5.1 % circles,
73.1 % squares, both collapsed); the latent merges at that width draw none.

## Supplement (post hoc): other zero latents, other rules for the shared tokens, and an oracle

Written and run after the independent review ([`code/supplement.py`](code/supplement.py)); nothing here was fixed
in advance, and none of it changes the experiment's outcome. It refines the parents' latents again (the decodes
agree with the main run's round trips within 0.012 of a weight; GPU arithmetic is not bit-reproducible) and decodes
at 0 and 100 steps:

- `lat_sum_z0enc`, `lat_stitch_z0enc`: as in the main run, but subtracting the encoder's unrefined zero latents;
- `lat_stitch_mean`, `lat_stitch_slerp` (width 128): the shared tokens get the mean or the spherical midpoint of
  the two parents' latents instead of z_A + z_B - z_0;
- `oracle_rt_sum`, `oracle_stitch` (width 128): not merges. The first is the round trip of the side-by-side stack
  `w_sum` itself; the second is the stitch with the shared tokens taken from the encoded stack. They show what the
  stitch could reach at best.

All 26 networks are in [`supplement/RESULTS.md`](supplement/RESULTS.md). At 100 steps, unmasked:

| Width | Network | Circles % | Squares % | Invalid % | Rel. sq. error to `w_sum` | W1 | b1 | W2 | b2 | W3 | b3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | `lat_sum_r100` (main run) | 0.0 | 0.0 | 100.0 | 65.7 | | | | | | |
| 64 | `lat_sum_z0enc_r100` | 0.0 | 0.0 | 100.0 | 2.02 | 2.75 | 1.82 | 0.68 | 0.94 | 0.59 | 5.47 |
| 128 | `lat_stitch_r100` (main run) | 0.0 | 0.0 | 100.0 | 1.08 | 0.028 | 3.7 | 0.017 | 4.6 | 1.7 | 8.4 |
| 128 | `lat_sum_z0enc_r100` | 0.0 | 0.0 | 100.0 | 1.12 | 0.59 | 1.99 | 0.48 | 1.65 | 0.99 | 6.92 |
| 128 | `lat_stitch_z0enc_r100` | 0.0 | 0.0 | 100.0 | 0.62 | 0.026 | 1.99 | 0.016 | 1.43 | 0.83 | 5.48 |
| 128 | `lat_stitch_mean_r100` | 0.0 | 0.0 | 100.0 | 0.25 | 0.020 | 0.64 | 0.011 | 0.91 | 0.85 | 0.38 |
| 128 | `lat_stitch_slerp_r100` | 0.0 | 0.0 | 100.0 | 0.21 | 0.020 | 0.76 | 0.011 | 0.48 | 0.71 | 0.32 |
| 128 | `oracle_stitch_r100` (not a merge) | 4.4 | 68.8 | 26.8 | 0.020 | 0.028 | 0.008 | 0.018 | 0.007 | 0.012 | 0.002 |
| 128 | `oracle_rt_sum_r100` (not a merge) | 5.5 | 70.0 | 24.5 | 0.003 | 0.004 | 0.000 | 0.001 | 0.001 | 0.004 | 0.000 |
| 128 | `w_sum` (weights; Experiment 9's `stack_sum`) | 5.1 | 73.1 | 21.8 | 0 | | | | | | |

- **The outcome stands.** All 18 supplementary latent merges draw 0 % circles and 0 % squares.
- **The refined z_0 explains the largest errors, not the failure.** With the encoder's z_0 the error of the latent
  sum at width 64 falls from 65.7 to 2.0 and that of the stitch at width 128 from 1.08 to 0.62: still at the
  distance of the all-zero network.
- **The shared tokens are the obstacle.** With the mean or the spherical midpoint in the shared tokens the stitch
  comes to 0.25 and 0.21 of the stack, but the biases and the output layer stay far off (0.4 to 0.9), and a network
  with the right hidden weights and wrong biases draws nothing.
- **The oracle bounds the stitch.** Given the shared tokens of the stack itself, the stitch decodes to within 0.020
  of the stack and draws what the stack draws (4.4 % circles, 68.8 % squares against 5.1 % and 73.1 %). The stack is
  Experiment 9's `stack_sum` baseline, a failure: the two parents' outputs are added at every denoising step. So
  even a perfect data-free stitch would not have merged the two models; what Opus added in Experiment 9, a switch
  that selects one parent per image, is not in either parent's latents.


## What was fixed in advance, and what was not

- **Frozen before any merge was decoded:** [`FROZEN.md`](FROZEN.md) lists the method, the widths, the primary
  networks, the criteria and the SHA-256 of the code, the conditioning vectors, Experiment 9's evaluator and the
  parents. `code/run_theta.py` refuses to run unless `code/freeze.py verify` passes; it passes after the runs.
- **Seen before the freeze** (stated in `FROZEN.md`): the round trip of each parent alone at width 64, which is why
  100 refinement steps is a level. Technical runs of the code on the circle and the triangle model, a pair that is
  not part of the experiment; in them the decoded latent mean and sum lay far from the weights' mean and sum, which
  is why `lat_slerp` and `lat_stitch` were added and named primary. No merge of A and B was decoded or scored before
  the freeze.
- **One failed launch.** The first launch stopped at once on an import error (a module name shared with Experiment
  9's code) before anything was generated. `run_theta.py` was fixed, `FROZEN.md` rewritten and the run started
  again.
- **After the runs:** `code/tables.py` and `code/diagnose.py` (distinct images, cosines, norms) only read the
  results. The supplement (`code/supplement.py`) was written after the review; its networks are not the
  experiment's results.
- **Not kept:** the latents of the main run, and the console output of the first technical run on the circle and
  triangle model (the run with 100 refinement steps, in which the decoded latent sum reached a relative squared
  error of 138; `FROZEN.md`'s "0.7 to 140" refers to it). The supplement stores its refined latents outside this
  repository.

## Independent review

A second agent, given the code and the records but not the reasoning behind them, checked the experiment after the
runs without changing any file.

- **Confirmed.** It rebuilt the padded parents and the weight-space controls with its own code (identical),
  recomputed all 357 relative errors and all nonzero counts (identical), re-ran Experiment 9's evaluator on all 60
  networks (every record identical) and the distinct-image counts (identical, also with its own sampler). With its
  own Theta code, not using `theta_merge.py`, it reproduced the unrefined decodes exactly (round trips, mean,
  spherical midpoint, sum, matched merges, stitch) and the 10-step ones within 3e-5. `freeze.py verify` passes and
  every frozen file is older than `FROZEN.md`, which is older than the run.
- **Found: the refined zero latents** (above). The numbers of `lat_sum` and `lat_stitch` at 10 and 100 steps depend
  on this choice; the supplement addresses it.
- **Found: the padded window positions matter.** Theta decodes a window of 2,048 tokens; these networks fill 275 or
  403 of them, and the rest is padding that every token attends to. `theta_merge.py` combines the padding's latents
  like the others, and refinement moves them. With other conventions for the padding the review got other errors
  (unrefined `lat_sum` at width 64: 1.9 as run, 3.5 to 13 with one network's or zero padding latents; `lat_mean`:
  1.1 to 1.8 against 1.5), and none brought a merge near its counterpart.
- **Found: the window convention matters for the round trip.** Theta's `train.ipynb` cuts the window to the valid
  tokens. Encoded and decoded that way, unrefined, A draws 0 % circles (62.4 % with the padded window) and B 14.6 %
  squares (9.0 %); the latent mean and spherical midpoint then have errors of 0.43 and 0.39 to `w_mean` (1.55 and
  0.57 padded) and still draw no shape.
- **Found: what the stitch's failure is due to.** With the 147 shared tokens taken from the encoded side-by-side
  stack itself, the unrefined stitch decodes to within 0.056 of the stack and draws 14.6 % circles and 37.6 %
  squares, close to the stack's own round trip (20.5 % and 36.3 %). So the single-parent tokens are not the
  obstacle; the shared tokens are.
- **Wording.** It corrected several statements of this README (errors and percentages quoted for the wrong width,
  one tensor's error, an overstated "almost exactly"), and asked for the framing now at the top: every weight-space
  counterpart fails too, and only the merges at 100 steps test merging as such.

## Limits

- One checkpoint (theta-3B), one pair of parents, one choice of tensor names for the conditioning vectors, no text
  description for the decoder.
- This is not a use Theta's authors claim. They show embedding, reconstruction with 10 refinement steps, and
  optimizing latents against a loss on data; not arithmetic on latents. Their latent-optimization notebook also
  keeps the latents at the norm of the prior and adds the decoded change to the original weights, because decoding
  is inexact. Here `lat_mean` (RMS 0.61 to 0.84) and `lat_sum` (1.2 to 1.8) leave the norm of the parents' latents
  (0.85 to 1.07).
- 100 refinement steps is ten times the authors' setting, and the refined latents have more free values than the
  network has weights (275 tokens x 128 = 35,200 against 23,824, plus the padding's). Each parent's latents are
  fitted on their own; nothing ties the two sets to a common structure.
- These small DDPM networks are far from the models Theta was trained on, and its round trip is lossy even on
  those (its model card reports, for example, 60.4 % top-1 for a ResNet-50 of 76.3 %).
- The padded window and the latents of its padding are one convention among several (see the review).
- Only data-free latent arithmetic was tried, to keep Experiment 9's rule (no training, no data, no gradients on
  the networks' outputs). Theta's other use, optimizing latents against a loss on data, was not tried; it would be
  training.
- Padding puts A first and B last. Other placements were not tried.
- S2 passes trivially for a network that draws no circle and no square (the variety check needs 20 samples of a
  class), as in Experiment 9; such a network fails on S1.

## Files

```
README.md, RESULTS.md         this file; every network's row
FROZEN.md, FROZEN_HEADER.md   what was fixed before the run, with hashes
validation.log                padded parents equal the parents; controls equal Experiment 9's baselines
lape/vectors.npz              the conditioning vectors; lape/validation.log: the embedder check
networks/width_<H>/<name>.npz every network (W1, b1, W2, b2, W3, b3; float32), <name> = method + _r<steps>
networks/width_<H>.json       per network: counterpart, relative squared error per tensor, nonzero count;
                              latent statistics; the refinement error at every step
eval/width_<H>/<name>.json    Experiment 9's evaluation and the verdict; <name>_samples.txt: the first 24 samples
diagnostics.json              cosines, norms and distinct images per network (after the runs)
theta_run.log, theta_console.log, score.log   logs
code/theta_merge.py           padding, latents, refinement, merges (shared by Experiments 12-14)
code/lape.py                  the conditioning vectors and their check
code/config.py, run_theta.py  this experiment's parents and widths; the run
code/score.py, tables.py, diagnose.py, validate.py, freeze.py
code/supplement.py, supplement_table.py   the post-hoc supplement and its table
supplement/                   the supplement's networks, eval, RESULTS.md, logs
```

Run: `python code/run_theta.py lape`, then `python code/run_theta.py` in the conda environment `theta` (GPU, about
25 minutes); `code/score.py` and `code/diagnose.py` with `<venvs>/sandbox_full/bin/python`. The Theta checkpoint
(14 GB) and the embedder (15 GB) are downloaded from Hugging Face and are not part of this repository.

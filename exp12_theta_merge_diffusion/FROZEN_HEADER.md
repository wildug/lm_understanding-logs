# Experiment 12: what was fixed before any merged network was decoded

Written by `code/freeze.py write`; `code/run_theta.py` refuses to run unless `code/freeze.py verify` finds every file
below unchanged.

- **Model:** `weightspacelabs/theta-3B` (revision `a1c6d97c`), package `wsl-theta` 1.0.1, float32, no text
  description (the learned null vector). Per-tensor conditioning vectors (LAPE): `lape/vectors.npz`, from a local
  `Qwen/Qwen3-Embedding-8B` (revision `1d8ad4ca`), tensor names `0.weight`, `0.bias`, `2.weight`, `2.bias`,
  `4.weight`, `4.bias`.
- **Method** (`code/theta_merge.py`, no data, no forward pass of a parent, no loss on outputs): the parents are
  zero-padded into a network of width H (A in units 0-63, B in the last 64 units), encoded, the latents refined
  toward the network's own weights with Adam (learning rate 0.05, as in Theta's `refine.ipynb`) for 0, 10 and 100
  steps, combined (`lat_mean` = 0.5 z_A + 0.5 z_B; `lat_slerp` = their spherical midpoint token by token;
  `lat_sum` = z_A + z_B - z_0 with z_0 the latents of the all-zero network; at width 128 `lat_stitch` = z_A in the
  tokens only A occupies, z_B in those only B occupies, z_A + z_B - z_0 in the shared ones; at width 64 also
  `lat_matched_mean` and `lat_matched_slerp` with B's units first permuted by Experiment 9's weight matching) and
  decoded once. At width 128 each merge is also kept `_masked` (entries outside the union of the padded parents'
  supports set to 0). Round trips of each padded parent alone (`rt_A`, `rt_B`) and the same arithmetic on the weights
  (`w_mean`, `w_sum`, `w_matched_mean`, `w_parent_A`, `w_parent_B`) are generated alongside. Every network is
  generated once and every one is reported.
- **Widths:** 64 (Experiment 9's fixed_size) and 128 (its free_shape, both parents side by side; Experiment 9's limit
  of 47,648 nonzero parameters is met only by the `_masked` networks).
- **Primary networks** (named before the run): width 64 `lat_slerp_r100`, width 128 `lat_stitch_masked_r100`.
- **Scoring** (`code/score.py`): Experiment 9's evaluator, unchanged: 1,000 samples with the noise seed 424242, its
  classifier and its variety check. S1 circles >= 25 %, squares >= 25 %, circles + squares >= 80 %; S2 neither the
  circles nor the squares collapse; success = S1 and S2; partial = S2 and both shapes >= 5 %; failure otherwise.
  Experiment 9's S3 (provenance of an edit script) does not apply.
- **Seen before this freeze:** the round trip of each parent alone at width 64 (encoder latents: 62 % circles for A,
  9 % squares for B; 10 refinement steps: 48 % and 3 %; 99 steps: 98.9 % and 97.2 %), which is why 100 steps is a
  level; technical runs of the code on the circle and the triangle model, a pair that is not part of the experiment
  (not scored). In them the decoded latent mean and sum lay far from the mean and sum of the weights (relative
  squared error 0.7 to 140) and their latents off the norm of the parents' latents (RMS 0.78 and 1.5 against 1.0),
  which is why `lat_slerp` and `lat_stitch` were added and named primary. No merge of A and B was decoded or scored
  before the freeze.

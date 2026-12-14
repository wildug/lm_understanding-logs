# Experiment 13: what was fixed before any merged network was decoded

Written by `../exp12_theta_merge_diffusion/code/freeze.py write` (run in `code/`); `code/run_theta.py` refuses to run
unless every file below is unchanged.

- **Model, method:** Experiment 12's (`weightspacelabs/theta-3B`, revision `a1c6d97c`, `wsl-theta` 1.0.1;
  `../exp12_theta_merge_diffusion/code/theta_merge.py`): zero-padded parents (A = Astra's Breakout network in units
  0-31, B = Astra's Asterix network in the last 32 units), encoded, refined toward their own weights for 0, 10 and
  100 steps; `lat_mean`, `lat_slerp` and `lat_sum` decoded once (at width 32 also `lat_matched_mean` and
  `lat_matched_slerp`, B's units first permuted by Experiment 10's weight matching; at width 64 also `lat_stitch`,
  and each merge also `_masked`); round trips and the same arithmetic on the
  weights alongside. No data, no game, no forward pass of a parent. Conditioning vectors: `lape/vectors.npz`. Every
  network is generated once and every one is reported.
- **Widths:** 32 (Experiment 10's fixed_size) and 64 (its free_shape, both parents side by side; Experiment 10's
  limit of 40,972 nonzero parameters is met only by the `_masked` networks).
- **Primary networks** (named before the run): width 32 `lat_slerp_r100`, width 64 `lat_stitch_masked_r100`.
- **Scoring** (`code/score.py`): Experiment 10's evaluator, unchanged (Experiment 5's: 1,000 episodes per game). S1
  Breakout >= 50 % of A's score and Asterix >= 50 % of B's; S2 the policy reacts to the state in both games (mean
  total-variation distance >= 0.05); success = S1 and S2; partial = S2 and both scores >= 10 % of the parent's;
  failure otherwise. Experiment 10's S3 (provenance of an edit script) does not apply.
- **Seen before this freeze:** the reconstruction error of each parent alone at width 32: relative squared error 0.73
  (A) and 0.76 (B) from the encoder's latents, 0.67 and 0.56 after 99 refinement steps. Theta does not reproduce
  these hand-written networks (most weights 0, single values up to 1,000), so a failure of every round trip, and
  with it of every merge, is expected; the reconstructions were not played. No merge of A and B was decoded before
  the freeze.

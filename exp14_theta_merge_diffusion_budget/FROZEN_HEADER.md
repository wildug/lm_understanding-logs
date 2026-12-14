# Experiment 14: what was fixed before any merged network was decoded

Written by `../exp12_theta_merge_diffusion/code/freeze.py write` (run in `code/`); `code/run_theta.py` refuses to run
unless every file below is unchanged.

- **Model, conditioning vectors, method:** Experiment 12's (`weightspacelabs/theta-3B`, revision `a1c6d97c`,
  `wsl-theta` 1.0.1; `../exp12_theta_merge_diffusion/code/theta_merge.py`): zero-padded parents (A in units 0-63, B
  in units H-64 .. H-1), encoded, refined toward their own weights for 0, 10 and 100 steps; `lat_mean`, `lat_slerp`,
  `lat_sum` and `lat_stitch` decoded once, each also `_masked`; round trips and the same arithmetic on the weights alongside. No data, no
  forward pass of a parent. Every network is generated once and every one is reported.
- **Widths:** H = 80, 96, 112 (Experiment 11's); the parents overlap in 48, 32 and 16 units.
- **Primary network** at each width (named before the run): `lat_stitch_masked_r100`.
- **Scoring:** Experiment 9's evaluator through `../exp12_theta_merge_diffusion/code/score.py`, unchanged: S1 circles
  >= 25 %, squares >= 25 %, circles + squares >= 80 %; S2 neither class collapses; success = S1 and S2; partial = S2
  and both shapes >= 5 %; failure otherwise.
- **Seen before this freeze:** what Experiment 12's freeze lists (the parents' round trips at width 64). No network of
  these widths was decoded before the freeze, except in technical runs of the code on the circle and the triangle
  model at width 80 (not scored).

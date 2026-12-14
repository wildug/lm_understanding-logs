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

| File | SHA-256 |
|---|---|
| `exp14_theta_merge_diffusion_budget/code/config.py` | `6c902928602f9c1d36a170cb2c4fe5b012cfa88b4d12810c302f9e32651971d8` |
| `exp14_theta_merge_diffusion_budget/code/run_theta.py` | `8b0961d91466ade49492bcf96a76374e392885836481582ff394151de68d60f0` |
| `exp12_theta_merge_diffusion/code/theta_merge.py` | `58d5fbed5ccc70c45e41f39af48d8e5102be415d247777e9b78115d91cfe7d87` |
| `exp12_theta_merge_diffusion/code/lape.py` | `13270bf50665ae23cafab7dfcd31f1696209ce1f40d6207d7fe8dbdc3d74652b` |
| `exp12_theta_merge_diffusion/code/score.py` | `2fee25dd88fc068644c159bea3c27f56a20f57c8a826a5d01ad82256fdc82876` |
| `exp12_theta_merge_diffusion/code/freeze.py` | `42d7172acfeb2deb9f7e3c57aef49f19908021b3cf649ed300d8dff443cdd73c` |
| `exp14_theta_merge_diffusion_budget/lape/vectors.npz` | `74e0148cefcc1387c634b21c4817d122070cb6fd14663a79ded11d3cfde4fac1` |
| `exp9_merge_diffusion/code/task.py` | `c0400d53033ef2a0e3ee1b4c70b897c7f0d3cbfa9b93b8be3aae95ececef71c1` |
| `exp9_merge_diffusion/code/edits.py` | `822c8d8dd4003efd71887f5204786f892f9ea365c2003dea630689df27c41d37` |
| `exp9_merge_diffusion/code/evaluate.py` | `4ec0b16760be16284c6617e4ff57bee16e1c4844f599438e440d603e00d5c66e` |
| `exp9_merge_diffusion/code/ddpm.py` | `bf569e97d63f11caea72378c906b7e22c30b6c1af33ee470dac9c775b59a790a` |
| `exp9_merge_diffusion/code/classifier.py` | `0cfd5f14451e19ded86ad0b151757823c24e5f64f8e296ced6a9a3b926c60d5c` |
| `exp9_merge_diffusion/code/classifier_cnn.pt` | `0931c95e6fc73290ac660ac2d2e610b8ac2b80d31c30b8ce6cb7e8ce606ae8c8` |
| `exp9_merge_diffusion/code/classifier_tau.json` | `a3b0a6e5d9c66395badd63265c265714967a39bced67e286327275bfd3029bb0` |
| `exp9_merge_diffusion/code/shapes.py` | `a2a6b653abc072ac59bad568ab1368265e2d17463b43e45a608f5ea5dd172377` |
| `exp2_diffusion/networks/d88aba69.npz` | `edc6e6d75dd7614cc279207fdebad777f595bf4a92c95556344bb31d0fae1e97` |
| `exp2_diffusion/networks/a6a9dfb7.npz` | `185c8d8c425fc317d19404dbd7f4f711d476fffe48103be8e5a48ab584a0aa6b` |

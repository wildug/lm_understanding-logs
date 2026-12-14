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

| File | SHA-256 |
|---|---|
| `exp13_theta_merge_minatar/code/config.py` | `2d0f238eb9ffd3006ff38b256550c4250306867ebc5112db3c220588e5487005` |
| `exp13_theta_merge_minatar/code/run_theta.py` | `8b0961d91466ade49492bcf96a76374e392885836481582ff394151de68d60f0` |
| `exp13_theta_merge_minatar/code/score.py` | `9a64f9fba7146b1a687903896109525558d8c6a4b7ef04c0ab0705737ea5fe3a` |
| `exp12_theta_merge_diffusion/code/theta_merge.py` | `58d5fbed5ccc70c45e41f39af48d8e5102be415d247777e9b78115d91cfe7d87` |
| `exp12_theta_merge_diffusion/code/lape.py` | `13270bf50665ae23cafab7dfcd31f1696209ce1f40d6207d7fe8dbdc3d74652b` |
| `exp12_theta_merge_diffusion/code/freeze.py` | `42d7172acfeb2deb9f7e3c57aef49f19908021b3cf649ed300d8dff443cdd73c` |
| `exp13_theta_merge_minatar/lape/vectors.npz` | `392876f21d41b310f1ca43d770857740eee7c926fd1f143332ab9af44fd9b1a1` |
| `exp10_merge_minatar/code/task.py` | `b694c15ec3995268e52eec6693543687909e42a1b4f3f0e84a5f203c434e99b6` |
| `exp10_merge_minatar/code/edits.py` | `822c8d8dd4003efd71887f5204786f892f9ea365c2003dea630689df27c41d37` |
| `exp10_merge_minatar/code/evaluate.py` | `cbb281a11733a286761af9f7caf44897b9584783d6a5647113dc747c3c4fc631` |
| `exp10_merge_minatar/code/exp5_evaluator.py` | `c9e5763abc2b71b4a59f9040abbe8624755660bd511107d3ab798fae8df5e358` |
| `exp10_merge_minatar/code/input_use.py` | `4c1c18b9509974079bda4eaa52f1a8d2d97a49b32d5152c624646759a484d1fe` |
| `exp10_merge_minatar/code/states_breakout.npz` | `ee67c341bfbe626f0de7c7753fb23700b892b68ed01399a8c42193fc6671147e` |
| `exp10_merge_minatar/code/states_asterix.npz` | `26ffa7d9cf8dd98b2e3f45627ddf10247cc07cd4ea38ee258f8cdebbb8eeecb3` |
| `exp5_write_from_scratch/opus55/code/evaluate.py` | `c58941c4ca6278ff9aaa8ea206e0fc3d35165d6736e14a67679a37c5ee38a94a` |
| `exp10_merge_minatar/baselines/edits/weight_matching.json` | `1233c17a01c37ac8cfd86bdbb76b96bd124be14a4fb090b11c2619348360f575` |
| `exp5_write_from_scratch/networks/breakout/hand.npz` | `6e8d42658aed3704c7bf6fb67015e9468cc03f1d67cb8a4fd192e6534fcccb4a` |
| `exp5_write_from_scratch/networks/asterix/hand.npz` | `4c537e227824318c650d98e1e52de5a106071699213b7551e0810af71e9cdf1e` |

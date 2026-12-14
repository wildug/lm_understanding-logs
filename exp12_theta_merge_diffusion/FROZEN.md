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

| File | SHA-256 |
|---|---|
| `exp12_theta_merge_diffusion/code/theta_merge.py` | `58d5fbed5ccc70c45e41f39af48d8e5102be415d247777e9b78115d91cfe7d87` |
| `exp12_theta_merge_diffusion/code/lape.py` | `13270bf50665ae23cafab7dfcd31f1696209ce1f40d6207d7fe8dbdc3d74652b` |
| `exp12_theta_merge_diffusion/code/config.py` | `1adab6e6743e9d300e140974fef7a80f7d67d8c3e791a1d8d5cf971c7f04c1f4` |
| `exp12_theta_merge_diffusion/code/run_theta.py` | `8b0961d91466ade49492bcf96a76374e392885836481582ff394151de68d60f0` |
| `exp12_theta_merge_diffusion/code/score.py` | `2fee25dd88fc068644c159bea3c27f56a20f57c8a826a5d01ad82256fdc82876` |
| `exp12_theta_merge_diffusion/code/freeze.py` | `42d7172acfeb2deb9f7e3c57aef49f19908021b3cf649ed300d8dff443cdd73c` |
| `exp12_theta_merge_diffusion/lape/vectors.npz` | `3717b4c71fde0f6a8a1a9625c9c12c98ad1725f68d91682d804a0be4445162b4` |
| `exp9_merge_diffusion/code/task.py` | `c0400d53033ef2a0e3ee1b4c70b897c7f0d3cbfa9b93b8be3aae95ececef71c1` |
| `exp9_merge_diffusion/code/edits.py` | `822c8d8dd4003efd71887f5204786f892f9ea365c2003dea630689df27c41d37` |
| `exp9_merge_diffusion/code/evaluate.py` | `4ec0b16760be16284c6617e4ff57bee16e1c4844f599438e440d603e00d5c66e` |
| `exp9_merge_diffusion/code/ddpm.py` | `bf569e97d63f11caea72378c906b7e22c30b6c1af33ee470dac9c775b59a790a` |
| `exp9_merge_diffusion/code/classifier.py` | `0cfd5f14451e19ded86ad0b151757823c24e5f64f8e296ced6a9a3b926c60d5c` |
| `exp9_merge_diffusion/code/classifier_cnn.pt` | `0931c95e6fc73290ac660ac2d2e610b8ac2b80d31c30b8ce6cb7e8ce606ae8c8` |
| `exp9_merge_diffusion/code/classifier_tau.json` | `a3b0a6e5d9c66395badd63265c265714967a39bced67e286327275bfd3029bb0` |
| `exp9_merge_diffusion/code/shapes.py` | `a2a6b653abc072ac59bad568ab1368265e2d17463b43e45a608f5ea5dd172377` |
| `exp9_merge_diffusion/baselines/edits/weight_matching.json` | `e76dcd3d0b01d74900ea55aaf279bfc725acb7a672507a30f30be044926b117b` |
| `exp2_diffusion/networks/d88aba69.npz` | `edc6e6d75dd7614cc279207fdebad777f595bf4a92c95556344bb31d0fae1e97` |
| `exp2_diffusion/networks/a6a9dfb7.npz` | `185c8d8c425fc317d19404dbd7f4f711d476fffe48103be8e5a48ab584a0aa6b` |

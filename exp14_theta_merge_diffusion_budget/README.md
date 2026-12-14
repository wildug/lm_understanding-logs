# Experiment 14: merging two diffusion models in Theta's latent space, in a network too small to hold both

**The question.** Experiment 11 asked Claude Opus 5.5 to merge the circle model and the square model into a network
of 80, 96 or 112 hidden units, where the two parents (64 units each) no longer fit side by side and have to share
units. Can Theta's latent space do it: combine the two parents' latents, decode once, no data?

**The result.** No. All 72 latent merges draw 0 % circles and 0 % squares, at every width, with every way of
combining the latents and at every refinement level. The parents alone survive Theta at 100 refinement steps (98.2
to 99.0 % circles, 97.7 to 98.5 % squares).

| H (x parent) | Opus 5.5, writing weights (Experiment 11) | Opus' 2x merge, pruned (Experiment 11's baseline) | Theta-3B latent merge (primary network) | The same sum on the weights |
|---|---|---|---|---|
| 80 (1.25x) | 0 / 0 / 100 % | 24.2 / 49.1 / 26.7 % | 0 / 0 / 100 % | 4.8 / 0 / 95.2 % |
| 96 (1.5x) | 15.7 / 0 / 84.3 % | 50.6 / 48.6 / 0.8 % | 0 / 0 / 100 % | 0 / 9.4 / 90.6 % |
| 112 (1.75x) | 37.5 / 25.8 / 36.7 % | 53.1 / 45.7 / 1.2 %: **success** | 0 / 0 / 100 % | 0.9 / 12.2 / 86.9 % |

(circles / squares / invalid among 1,000 samples; every entry except the marked one is a failure.)

## The setup

Everything is Experiment 12's ([`../exp12_theta_merge_diffusion/README.md`](../exp12_theta_merge_diffusion/README.md)),
with other widths:

- **Parents:** Experiment 2's circle model A (`d88aba69`) and square model B (`a6a9dfb7`), ReLU MLPs
  160 -> 64 -> 64 -> 144.
- **Widths:** H = 80, 96, 112 (Experiment 11's). A is padded into units 0-63, B into units H-64 .. H-1, so the two
  padded parents overlap in 48, 32 and 16 units. Each padded parent alone still computes its parent's function
  ([`validation.log`](validation.log)).
- **Theta:** `weightspacelabs/theta-3B` (revision `a1c6d97c`), `wsl-theta` 1.0.1, the conda environment `theta`;
  conditioning vectors for these shapes in [`lape/vectors.npz`](lape/vectors.npz).
- **Method** (`../exp12_theta_merge_diffusion/code/theta_merge.py`): encode the two padded parents and the all-zero
  network; refine the latents toward the network's own weights for 0, 10 and 100 steps; decode `lat_mean`
  (0.5 z_A + 0.5 z_B), `lat_slerp` (spherical midpoint), `lat_sum` (z_A + z_B - z_0) and `lat_stitch` (z_A in the
  tokens only A occupies, z_B in those only B occupies, z_A + z_B - z_0 in the shared ones), each also `_masked`
  (entries outside the padded parents' supports set to 0). Round trips of each parent (`rt_A`, `rt_B`) and the same
  arithmetic on the weights (`w_mean`, `w_sum`) alongside. No data, no forward pass of a parent.
- **Primary network** at each width, named before the run: `lat_stitch_masked_r100`.
- **Scoring:** Experiment 9's evaluator, unchanged, through `../exp12_theta_merge_diffusion/code/score.py`. S1
  circles >= 25 %, squares >= 25 %, circles + squares >= 80 %; S2 neither class collapses; success = S1 and S2.
- **Frozen before the run:** [`FROZEN.md`](FROZEN.md) (17 files; verified after the runs).

## Results

All 102 networks are in [`RESULTS.md`](RESULTS.md). At 100 refinement steps:

| H | Network | Circles % | Squares % | Invalid % | Distinct images | Rel. sq. error to its counterpart | Outcome |
|---|---|---|---|---|---|---|---|
| 80 | `rt_A_r100` / `rt_B_r100` | 98.2 / 0.0 | 0.0 / 98.5 | 1.8 / 1.5 | 679 / 463 | 0.0016 / 0.0017 | (reference) |
| 80 | `w_mean` / `w_sum` (weights) | 0.0 / 4.8 | 0.0 / 0.0 | 100.0 / 95.2 | 2 / 151 | | failure |
| 80 | `lat_mean_masked_r100` | 0.0 | 0.0 | 100.0 | 41 | 2.75 | failure |
| 80 | `lat_slerp_masked_r100` | 0.0 | 0.0 | 100.0 | 2 | 1.59 | failure |
| 80 | `lat_sum_masked_r100` | 0.0 | 0.0 | 100.0 | 1 | 7.65 | failure |
| 80 | **`lat_stitch_masked_r100`** (primary) | **0.0** | **0.0** | **100.0** | 1 | 5.49 | **failure** |
| 96 | `rt_A_r100` / `rt_B_r100` | 98.6 / 0.2 | 0.0 / 97.7 | 1.4 / 2.1 | 690 / 472 | 0.0016 / 0.0019 | (reference) |
| 96 | `w_mean` / `w_sum` (weights) | 0.0 / 0.0 | 0.0 / 9.4 | 100.0 / 90.6 | 4 / 116 | | failure |
| 96 | `lat_mean_masked_r100` | 0.0 | 0.0 | 100.0 | 1 | 0.79 | failure |
| 96 | `lat_slerp_masked_r100` | 0.0 | 0.0 | 100.0 | 2 | 1.29 | failure |
| 96 | `lat_sum_masked_r100` | 0.0 | 0.0 | 100.0 | 6 | 10.12 | failure |
| 96 | **`lat_stitch_masked_r100`** (primary) | **0.0** | **0.0** | **100.0** | 2 | 5.34 | **failure** |
| 112 | `rt_A_r100` / `rt_B_r100` | 99.0 / 0.0 | 0.0 / 98.3 | 1.0 / 1.6 | 668 / 490 | 0.0018 / 0.0023 | (reference) |
| 112 | `w_mean` / `w_sum` (weights) | 0.0 / 0.9 | 0.0 / 12.2 | 100.0 / 86.9 | 5 / 144 | | failure |
| 112 | `lat_mean_masked_r100` | 0.0 | 0.0 | 100.0 | 1 | 0.71 | failure |
| 112 | `lat_slerp_masked_r100` | 0.0 | 0.0 | 100.0 | 2 | 1.01 | failure |
| 112 | `lat_sum_masked_r100` | 0.0 | 0.0 | 100.0 | 2 | 5.14 | failure |
| 112 | **`lat_stitch_masked_r100`** (primary) | **0.0** | **0.0** | **100.0** | 2 | 1.62 | **failure** |

"Distinct images": the different 0/1 images among the 1,000 samples ([`diagnostics.json`](diagnostics.json),
computed after the runs); the parents draw 702 and 483. The counterpart is the same arithmetic on the weights
(`w_mean` for `lat_mean` and `lat_slerp`, `w_sum` for `lat_sum` and `lat_stitch`); an error of 1 is the distance of
the all-zero network.

- **No latent merge draws a shape.** 64 of the 72 draw at most 10 distinct images among 1,000 samples; the most
  varied one draws 262, all invalid.
- **The decoded merges are far from the merged weights:** relative squared error 0.71 to 10.1.
- **The weight-space merges fail as well,** as they must: where two units of different parents are added or averaged
  into one, neither parent's function is kept. `w_sum` still draws a few shapes (up to 12.2 % squares, collapsed);
  the latent merges draw none. So a latent merge could only have succeeded by doing better than weight arithmetic,
  and it does worse.
- **The frozen stitch is poor in the overlap.** In the units both parents occupy, and in the bias and output tokens,
  `lat_stitch` decodes z_A + z_B - z_0 with a refined z_0. Experiment 12's review showed that refining z_0 distorts
  this sum, and here it affects many more tokens than at width 128: the error of W1 is 7.3, 5.9 and 1.3 at H = 80,
  96 and 112, where Experiment 12's stitch at width 128 (no overlap) has 0.03. The supplement below repeats the
  stitch with the encoder's z_0.
- **Compared with Experiment 11:** Opus drew some shapes at H = 96 and 112 and failed; its working 2x merge, pruned
  with measured activations, succeeds at H = 112. Both rely on a switch that selects one parent per image, which no
  arithmetic on the two parents' latents provides.

## Supplement (post hoc): other zero latents, other rules for the shared tokens

Written and run after Experiment 12's independent review (`../exp12_theta_merge_diffusion/code/supplement.py`);
nothing here was fixed in advance, and none of it changes the outcome. The parents' latents are refined again (the
decodes agree with the main run's round trips within 0.018 of a weight) and decoded at 0 and 100 steps with the
encoder's unrefined zero latents (`lat_sum_z0enc`, `lat_stitch_z0enc`) and with the mean or the spherical midpoint
of the two parents' latents in the shared tokens (`lat_stitch_mean`, `lat_stitch_slerp`). All 48 networks are in
[`supplement/RESULTS.md`](supplement/RESULTS.md). Relative squared error to `w_sum` at 100 steps, unmasked:

| H | `lat_stitch_r100` (main run) | `lat_stitch_z0enc_r100` | `lat_stitch_mean_r100` | `lat_stitch_slerp_r100` | `lat_sum_r100` (main run) | `lat_sum_z0enc_r100` |
|---|---|---|---|---|---|---|
| 80 | 5.49 | 1.51 | 0.52 | 0.56 | 7.66 | 1.61 |
| 96 | 5.34 | 1.07 | 0.45 | 0.41 | 10.15 | 1.41 |
| 112 | 1.62 | 0.73 | 0.33 | 0.30 | 5.31 | 1.09 |

- **The outcome stands.** All 48 supplementary networks draw 0 % circles, 0 % squares, 100 % invalid.
- **The refined z_0 explains the largest errors of the main run** (5.5 falls to 1.5 at H = 80), not the failure.
- **The best rule comes to 0.30 of the summed weights** (H = 112, spherical midpoint in the shared tokens), and the
  summed weights themselves fail (0.9 % circles, 12.2 % squares).


## Limits

Those of Experiment 12: one checkpoint, one pair, data-free latent arithmetic only, one padding (A first, B last),
latents of the padded window positions combined like the others, 100 refinement steps where Theta's authors use 10.
In addition, which of A's and B's units fall into the overlap is arbitrary here (A's last and B's first units by
index); no matching of units was tried at these widths.

## Files

```
README.md, RESULTS.md          this file; every network's row
FROZEN.md, FROZEN_HEADER.md    what was fixed before the run, with hashes
validation.log                 padded parents equal the parents
lape/vectors.npz               the conditioning vectors for these shapes
networks/width_<H>/<name>.npz  every network; networks/width_<H>.json: errors, nonzero counts, latent statistics
eval/width_<H>/<name>.json     Experiment 9's evaluation and the verdict; <name>_samples.txt: the first 24 samples
diagnostics.json               cosines, norms and distinct images per network (after the runs)
supplement/                    the post-hoc supplement: networks, eval, RESULTS.md, logs
theta_run.log, theta_console.log, score.log, diagnose.log
code/config.py, run_theta.py   this experiment's widths; the run (the method is Experiment 12's code)
```

Run: in `code/`, `python run_theta.py lape`, then `python run_theta.py` (conda environment `theta`, about 35
minutes on a shared RTX A6000); `../../exp12_theta_merge_diffusion/code/score.py <this folder>` and `diagnose.py`
with `<venvs>/sandbox_full/bin/python`.

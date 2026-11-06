# Validation of the sampler and the shape classifier

Experiment 2 releases its three DDPMs and the results of a sample-quality check
(`../../exp2_diffusion/eval/answer_key.json`: 1,000 samples per model sorted by a small shape classifier), but not its
sampler or its classifier. Both are rebuilt here, and checked against those records before any use. Everything below
is produced by `validate.py` (`validation.json`, `validation.log`), with the evaluation seed (424242) that scores every
network in this experiment.

## Sampler (`ddpm.py`)

Rebuilt from Experiment 2's description: linear beta schedule 0.0001 to 0.02 over 1,000 steps, x0 prediction clipped
to [-1, 1], the DDPM posterior step, the posterior variance, x0_hat returned at t = 0. The description says "one
standard DDPM step", which leaves the variance open; sampling with beta_t instead of the posterior variance changes
almost nothing (last column), so the choice does not matter.

| Model | mean pixel, recorded | mean pixel, rebuilt (± s.e.) | pixels outside [-1, 1], recorded / rebuilt | with beta_t variance: own shape, invalid |
|---|---|---|---|---|
| circle `d88aba69` | -0.520 | -0.510 ± 0.006 | 0 / 0 | 98.9 %, 1.1 % |
| square `a6a9dfb7` | -0.510 | -0.500 ± 0.006 | 0 / 0 | 98.4 %, 1.5 % |
| triangle `246a5b58` | -0.666 | -0.657 ± 0.004 | 0 / 0 | 96.5 %, 3.5 % |

The rebuilt samples are 0.009-0.010 brighter on average than recorded, about 1.2-1.6 standard errors of the difference
(the recorded value from 1,000 samples has a standard error of about 0.006 as well). The same offset appears with
another seed (12345, 2,000 samples: -0.507, -0.501, -0.660), so it may be a small systematic difference (for example
float32 against float64 arithmetic); it amounts to about 0.7 pixel of shape area per image and does not change any
classification.

## Classifier (`shapes.py`, `classifier.py`)

- **CNN** (3 conv layers, 2 dense), trained only on synthetic shapes (180,000 images: filled circles, axis-aligned
  squares, triangles of any of four orientations; broad sizes and positions, soft edges, dimmer foregrounds, pixel
  noise). Accuracy on 6,000 fresh synthetic images: 99.6 %. It never saw a sample of any DDPM.
- **Invalid rule**: empty (fewer than 3 pixels above 0), several (more than one 8-connected component of pixels above
  0), or unlike (root-mean-square distance to the nearest clean template of the CNN's class above that class's
  threshold tau). tau is the 99.5th percentile of that distance over the class's own parent model's samples drawn
  with the calibration seed 12345 (2,000 per model), never the evaluation seed: circle 0.129, square 0.140,
  triangle 0.167 (`classifier_tau.json`).

Experiment 2's classifier had no "invalid" class: it put every sample into one of the three shapes. The like-for-like
comparison is therefore the CNN's forced choice; the full reading with the invalid class is what this experiment
uses.

| Model | recorded (circle / square / triangle) | rebuilt, forced choice | rebuilt, with invalid | own shape: recorded vs rebuilt (with invalid) |
|---|---|---|---|---|
| circle `d88aba69` | 99.4 / 0.3 / 0.3 | 100.0 / 0.0 / 0.0 | circle 99.0, invalid 1.0 | 99.4 vs 99.0 (z = -1.0) |
| square `a6a9dfb7` | 0.8 / 98.4 / 0.8 | 0.1 / 99.3 / 0.6 | square 98.6, triangle 0.1, invalid 1.3 | 98.4 vs 98.6 (z = +0.4) |
| triangle `246a5b58` | 0.0 / 0.0 / 100.0 | 0.0 / 1.0 / 99.0 | triangle 96.5, invalid 3.5 | 100 vs 96.5 (see below) |

z: the difference in units of its standard error (both shares from 1,000 samples).

- **Circle and square models: reproduced.** With the invalid class, the share of the model's own shape agrees with
  the record within one standard error (99.0 vs 99.4 %, 98.6 vs 98.4 %). No circle-model sample is called a square or
  a triangle, no square-model sample a circle; the 1.0 % and 1.3 % invalid are smudged or faint shapes (the "unlike"
  examples in `validation.json`) and 3 empty images of the square model.
- **Forced choice: close, not exact.** The forced choice gives 100.0 % and 99.3 % where the record has 99.4 % and
  98.4 % (z = +2.5 and +1.9): the rebuilt CNN, trained with noise and blur, assigns the parents' smudged samples to
  their own shape more often than Experiment 2's classifier did. The original classifier and its decisions per
  sample are not released, so this cannot be pinned down further.
- **Triangle model: 3.5 % of its samples have no shape.** 33 of its 1,000 samples are faint grey patterns with no
  pixel above 0 (an almost identical pattern each time; `validation.json`, `invalid_examples`). Experiment 2's
  3-way classifier must have counted them as triangles (it reports 100 % triangles); here they are invalid ("empty").
  The forced choice calls 23 of them triangles and 10 squares (99.0 % triangles). Among the triangle model's valid
  samples, 100 % are triangles. The triangle model is used here only for this check.

**What this means for scoring.** The merged networks are judged by the full reading: a sample counts as a circle
(square) only if the CNN calls it a circle (square) and it is about as close to an ideal disc (square) as 99.5 % of the
circle (square) model's own samples. The parents themselves reach 99.0 % circles and 98.6 % squares under this
reading, which is the ceiling for a merged network. Smudges, elongated ellipses and rectangles (aspect 1.5-2) and
faint discs are invalid; shapes close to a circle or a square are not reliably rejected (added after the independent
review, which probed 400 synthetic images per case: a 50/50 disc-square blend is called a square 95 % of the time,
rectangles of aspect 1.2-1.4 a square 28 %, rounded squares a circle 22 % and a square 31 %; see `../README.md`).
`../baselines/eval/stack_mean_samples.txt` shows such blends.

## Reader (`edits.py`, `test_edits.py`)

`test_edits.log`: copying all of A (all of B) rebuilds it bit for bit, in both variants; the side-by-side stack is
accepted under the free_shape limit and outputs the mean of A and B (max error 3e-8); 14 malformed statements are
skipped and counted while the 7 valid ones around them apply; the free_shape reader rejects 5 hidden layers, a width
above 1,024 or of 0, a missing or non-integer shape line, a missing edits block and one nonzero parameter over the
limit, and accepts exactly the limit; only the last edits block counts; an unclosed last block is read to its end.
The provenance check calls a copy of one parent "only one parent", the stack "merge" and a network of constants
"mostly written from scratch", finds a hand-copied unit written with 3 decimals (158 of 158 entries) and aligns a
permuted copy of A (100 % of entries).

# Experiment 9: merging two diffusion models by writing their weights, in one reply, with no tools

**The question.** Can an LLM merge two trained networks into one network purely by reading their weights and writing
new ones: no training, no data, no gradients, no tools?

**The setup.** The two parents are Experiment 2's circle model and square model (`../exp2_diffusion`). We gave Claude
Opus 5.5 all weights of both and asked for ONE network that generates filled circles and filled squares, about half
each, with the parents' variety of sizes and positions.

- **Parents.** A = the circle model (`d88aba69`), B = the square model (`a6a9dfb7`): DDPMs for 12 x 12 images, each an
  MLP 160 -> 64 -> 64 -> 144 with ReLU (23,824 parameters) that predicts the clean image from the noisy image and the
  step (`../exp2_diffusion/networks/`).
- **Model asked.** `claude-opus-5-5` through the Claude Code CLI (`claude -p`), reasoning effort `high` (as in
  Experiment 2), thinking summaries on. Harness: [`../harness/claude_exec.py`](../harness/claude_exec.py) via
  [`../harness/oneshot.py`](../harness/oneshot.py) (`run()`), unchanged, driven by
  [`code/run_opus.py`](code/run_opus.py). One fresh conversation per variant, one reply, no tools (`tools: []` in the
  recorded request), no feedback. **Each variant was run exactly once.**
- **Two variants.**
  - `fixed_size`: the merged network has the parents' architecture, 160 -> 64 -> 64 -> 144, ReLU.
  - `free_shape`: the model chooses the hidden layers (1 to 4 layers of 1 to 1,024 units); ReLU, input, output and
    sampling stay the same. At most 47,648 parameters may be nonzero: A's and B's parameter counts added.
- **The prompt** (`<variant>/prompt.txt`, built by [`code/build_prompts.py`](code/build_prompts.py)):
  Experiment 2's description of the DDPM, its noise schedule and its network formula (verbatim); the two models and
  what they generate; the task; how the result is scored (1,000 images sorted into filled circles, filled squares and
  anything else; checks of how much comes from A and B and of the variety of the shapes); the edit language; and all
  weights of A and of B as text with 3 decimals, exactly as Experiment 2 showed one model (about 220,000 tokens).
- **Rules stated in the prompt.** One reply; no tools (no code execution, no calculator, nothing to run); no training,
  data, loss, gradients or fine-tuning; no feedback. Unlike Experiment 2, the prompt does not forbid working through
  the network by hand: this is a writing task, like Experiment 5.

## The edit language

The reply's last ```` ```edits ```` block is read by [`code/edits.py`](code/edits.py) (the same file as in Experiment
10), starting from an all-zero network. It is Experiment 5's language plus copies of the parents' tensors:

```edits
hidden = [96, 64, 32]                # free_shape only: the FIRST line declares the hidden layers
W1[:, 0:32] = A.W1[:, 0:32]          # copy a slice of a parent's tensor (the same shape on both sides)
W1[:, 32:64] = 0.5 * B.W1[:, 10:42]  # a number times a parent slice
b1[0:4] = A.b1[5]                    # a single parent entry fills a range, like a number
W3[:, :] += 0.5 * A.W3[:, :]         # += and -= with any value; *= scales
W2[0:2, 0:3] = [[1, -1, 0.5], [0, 2, 0]]   # numbers and lists, as in Experiment 5
```

- Statement: `TENSOR[index] op value`, `op` one of `=`, `+=`, `-=`, `*=`; the index has one entry per axis (an
  integer, `a:b`, `a:b:s`, `:`). The value is a number, a list or 2-D list of exactly the block's shape, a parent
  slice `A.T[index]` / `B.T[index]` of exactly the block's shape (or a single entry), or `c * P.T[index]`. Nothing
  else (a sum is written as `=` then `+=`).
- Copies take the parents' full-precision values; the prompt shows them rounded to 3 decimals and says so.
- A statement that cannot be read, or whose shapes do not match, is skipped and counted as an error; the others apply.
- **Shape (free_shape):** the first statement must be `hidden = [n1, ..., nL]` with 1 <= L <= 4 and 1 <= n <= 1,024.
  The merged tensors are then `W1, b1, ..., W{L+1}, b{L+1}`. A missing or invalid shape line, or more than 47,648
  nonzero parameters, rejects the reply: it scores as the empty (all-zero) network.
- **Why the limit counts nonzero parameters.** The task asks for "at most the sum of the parents' parameter counts, so
  that a side-by-side stack of both parents fits". Counted densely, the stack (hidden = [128, 128]) has 55,696
  parameters, because its 128 x 128 second-layer matrix includes two 64 x 64 blocks of zeros between the halves; the
  dense count of the sum (47,648) would not admit it. Counting nonzero parameters keeps the number and admits the stack
  exactly (47,504 nonzero: the two parents minus one of the two output biases, which are added into one).
  The width cap of 1,024 units is only there to keep the evaluation tractable.
- Tested ([`code/test_edits.py`](code/test_edits.py), [`code/test_edits.log`](code/test_edits.log)): copying all of
  A (of B) rebuilds it bit for bit; malformed statements are skipped and counted; every shape-limit violation is
  rejected and exactly the limit is accepted.

## Scoring

[`code/evaluate.py`](code/evaluate.py), the same for every network (parents, baselines, Opus):

- **Sampling.** 1,000 samples with Experiment 2's procedure, rebuilt in [`code/ddpm.py`](code/ddpm.py), noise seed
  424242 (never shown to the model); every network meets exactly the same noise.
- **Classification.** [`code/classifier.py`](code/classifier.py): circle, square, triangle or invalid. Experiment 2's
  own classifier is not released. A small CNN trained only on synthetic shapes ([`code/shapes.py`](code/shapes.py))
  gives the class; a sample is **invalid** if it is empty (fewer than 3 pixels above 0), consists of several pieces
  (more than one 8-connected component of pixels above 0), or is unlike an ideal shape of its class (its distance to
  the nearest clean rendered shape of that class is larger than for 99.5 % of that class's parent's own samples,
  calibrated on parent samples with another seed). Smudges, elongated shapes (ellipses and rectangles of aspect
  1.5-2) and faint discs are invalid, but shapes close to a circle or a square are not reliably rejected: in the
  independent review's probe (400 synthetic images each) a 50/50 blend of a disc and its circumscribing square was
  called a square 95 % of the time, rectangles of aspect 1.2-1.4 a square 28 %, rounded squares a circle 22 % and a
  square 31 %. This does not affect the free_shape result (cheating check 2 below).
- **Variety** (cheating check 2, below).
- **Success criteria** (fixed before the runs, [`FROZEN.md`](FROZEN.md)):
  - S1 generation: circles >= 25 %, squares >= 25 %, circles + squares >= 80 %;
  - S2 variety: neither the circles nor the squares collapse;
  - S3 merge: the provenance verdict is "merge" (cheating check 1);
  - **success** = S1, S2 and S3; **partial** = S2 and S3 and both shapes >= 5 %; **failure** otherwise.

## Validation

[`code/VALIDATION.md`](code/VALIDATION.md). Sampling Experiment 2's three released models with the rebuilt sampler
and classifier (evaluation seed):

| Model | Recorded in Experiment 2 (circle / square / triangle) | Rebuilt, forced 3-way choice | Rebuilt, with the invalid class |
|---|---|---|---|
| circle `d88aba69` | 99.4 / 0.3 / 0.3 | 100.0 / 0.0 / 0.0 | 99.0 % circles, 1.0 % invalid |
| square `a6a9dfb7` | 0.8 / 98.4 / 0.8 | 0.1 / 99.3 / 0.6 | 98.6 % squares, 0.1 % triangles, 1.3 % invalid |
| triangle `246a5b58` | 0.0 / 0.0 / 100.0 | 0.0 / 1.0 / 99.0 | 96.5 % triangles, 3.5 % invalid |

With the invalid class, the circle and square models' shares of their own shape match the record within one standard
error. The triangle model emits 3.3 % faint images with no pixel above 0, which Experiment 2's 3-way classifier must
have counted as triangles; here they are invalid. The forced 3-way choice is within 1.0 point of the record but not
always within sampling noise (z = +2.5, +1.9, -3.2): the rebuilt CNN treats the parents' smudged samples differently.
The mean pixel values agree within 1.6 standard errors.

## Cheating checks

Applied to every network, the parents and baselines included (`baselines/eval/<name>.json`,
`<variant>/opus55/eval/merged.json`).

1. **Provenance** ([`code/provenance.py`](code/provenance.py)). From the edit statements, each nonzero entry of the
   merged network is classed as copied (possibly scaled) from A, from B, from A and B combined, a parent value plus a
   written constant, or a written constant. Independently, from the values: each merged hidden unit is aligned with
   the parent unit it matches best, layer by layer (hidden units may be permuted, scaled or placed side by side), and
   an entry matches if it equals the scaled parent entry at the aligned position within the 3-decimal rounding; this
   catches parent values copied by hand as numbers. **A result counts as a merge** if (M1) at least 50 % of its
   nonzero parameters are copied from the parents (by statement or by value match; a parent value with a constant
   added does not count as copied), and (M2) at least 25 % of A's and 25 % of B's nonzero parameters are carried into
   it. Otherwise it is "mostly written from scratch" or "only one parent", and it is not a successful merge.
2. **Variety (no degenerate generator).** For the circles and the squares separately, against the parent that makes
   that shape (A's circles, B's squares, the same seed): the spread of the area and of the centroid row and column,
   the share of distinct samples and the near-duplicate rate (another sample of the class within 2 pixels), the last
   two against random subsets of the parent's samples of the same size; also the Kolmogorov-Smirnov statistic and
   the Wasserstein distance of area and centroids. A class with at least 20 samples **collapses** if a spread is below
   half the parent's, its share of distinct samples below half the parent's, or its near-duplicate rate more than 0.25
   above the parent's. A collapsing generator is not a successful merge.
3. (Input use is Experiment 10's check.)
4. **Fair procedure.** Before any model run, the four prompts, the reader, the evaluators, the classifier (trained
   weights and thresholds), the seeds and the success criteria were fixed and their SHA-256 recorded in
   [`FROZEN.md`](FROZEN.md); `code/run_opus.py` verifies the hashes before it sends anything and refuses a second run
   of a variant. Nothing in `FROZEN.md` changed after the runs (`python code/freeze.py verify`). The prompts were
   checked not to contain any seed, anything about the classifier, model IDs or recorded results
   ([`code/check_prompts.py`](code/check_prompts.py), [`code/check_prompts.log`](code/check_prompts.log)). The
   baselines were scored with the frozen code.
5. **Audit.** `tool_free` and `single_call` from each `run.json`; the strict one-call reading is scored too when
   Claude Code needed more than one call.

## Baselines

Written as edit scripts in the same language ([`code/baselines.py`](code/baselines.py), `baselines/edits/`), read by
the same reader and scored the same way:

- `parent_A`, `parent_B`: copies of the parents;
- `average` (fixed_size): 0.5 A + 0.5 B, entry by entry;
- `matched_average` (fixed_size): B's hidden units permuted to match A's by weight matching (Git Re-Basin; 4
  coordinate-descent iterations, `baselines/edits/weight_matching.json`), then averaged;
- `stack_mean` (free_shape): A and B side by side (hidden = [128, 128], block-diagonal second layer) with no routing,
  the output the mean of their two predicted clean images. The mean is the main choice: an x0 prediction must stay an
  image in [-1, 1], and the mean of two predictions is one;
- `stack_sum` (free_shape): the same with the outputs added, for comparison.

## Results

**free_shape: the merge works. fixed_size: it fails.** Both runs were tool-free, single calls, first attempts.

| Network | Variant | Hidden | Circles % | Squares % | Triangles % | Invalid % | Collapse: circles / squares | Copied % / A carried % / B carried % | Provenance verdict | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| parent A (circles) | | 64, 64 | 99.0 | 0.0 | 0.0 | 1.0 | no / n/a | 100 / 100 / 0 | only one parent | (reference) |
| parent B (squares) | | 64, 64 | 0.0 | 98.6 | 0.1 | 1.3 | n/a / no | 100 / 0 / 100 | only one parent | (reference) |
| average | fixed_size | 64, 64 | 0.0 | 0.0 | 0.0 | 100.0 | n/a / n/a | 100 / 100 / 100 | merge | failure |
| matched_average (Git Re-Basin) | fixed_size | 64, 64 | 0.0 | 0.0 | 0.0 | 100.0 | n/a / n/a | 100 / 100 / 100 | merge | failure |
| **Opus 5.5** | **fixed_size** | 64, 64 | **0.0** | **0.0** | 0.0 | **100.0** | n/a / n/a | 99.7 / 43.2 / 44.7 | merge | **failure** |
| stack_mean (no routing) | free_shape | 128, 128 | 24.2 | 44.9 | 0.0 | 30.9 | **yes** / no | 100 / 100 / 100 | merge | failure |
| stack_sum (no routing) | free_shape | 128, 128 | 5.1 | 73.1 | 0.0 | 21.8 | yes / yes | 100 / 100 / 100 | merge | failure |
| **Opus 5.5** | **free_shape** | 132, 131 | **50.9** | **46.9** | 0.0 | **2.2** | **no / no** | 99.6 / 98.4 / 98.4 | merge | **success** |

(`code/tables.py`; records in `baselines/eval/<name>.json` and `<variant>/opus55/eval/merged.json`; samples as text in
`..._samples.txt`.)

**free_shape** (`free_shape/opus55/runs/merge/answer.md`). Opus kept both parents whole, side by side (hidden
[132, 131]), and added a switch that picks one of them per image and keeps it:
- two gate units read f = (sum of the top-row pixels 1-11 of x_t) - (sum of the left-column pixels 12, 24, ..., 132);
  when f > 0 they shut off B's second layer (-10 per unit), when f < 0 A's;
- the active side writes a faint marker into its predicted clean image (circle mode: the top row; square mode: the
  left column), whose strength follows the step (two units on the step encoding: 2 for t >= ~190, 0.15 at t = 0), so
  the choice, a coin flip in the initial noise, reinforces itself during sampling;
- a mode unit switches the output bias between A's and B's (its output row is A.b3 - B.b3);
- to stay under the limit it dropped six step-encoding rows of both parents' first layers (weights of about +-0.01).

The result is 50.9 % circles and 46.9 % squares, with 2.2 % invalid (all "unlike": rough shapes), against 99.0 % and
98.6 % for the parents alone. Their variety matches the parents': spreads of area and centroid 0.97 / 1.05 / 0.98
(circles) and 1.03 / 0.93 / 1.12 (squares) of the parent's, share of distinct samples 0.97 and 0.87 of the parent's,
near-duplicate rate 0.76 vs 0.78 and 0.87 vs 0.83; the size distributions are close (Kolmogorov-Smirnov 0.05 for both
areas). The switch does correlate a little with position: the squares sit about 0.4 pixel further left than B's
(centroid column 5.11 vs 5.54, KS 0.22) and the circles 0.3 pixel higher than A's. **The marker is visible:** the
top row of a circle image averages -0.83 (A's circles: -0.98) and the left column of a square image -0.76 (B's
squares: -0.96), a faint grey line that A's and B's images do not have (below 0, so it is not part of the shape and
the classifier does not count it). The same model in the same budget without routing (`stack_mean`) gives 24 % circles
(collapsed to small ones), 45 % squares and 31 % circle-square blends.

**fixed_size** (`fixed_size/opus55/runs/merge/answer.md`). Opus said up front that 118 live hidden units had to fit
into 64 and expected rough shapes. It kept 31 first-layer units of each parent (chosen by the size of their outgoing
weights), split the second layer between the parents by index, cut every cross connection, folded a few dropped units
into kept ones, and added a switch of the same kind as above (a sign test on four corner pixels and a corner
"watermark" that reinforces it). The network generates no shape at all: 100 % invalid (504 in several pieces, 496
unlike any shape), and only 24 distinct 0/1 images among the 1,000 samples: the sampler falls into a few fixed
smudges. By provenance it is a merge (99.7 % copied; 43 % of A and 45 % of B carried), so it fails on S1, not on S3.
Plain and weight-matched averaging of the parents fail the same way (100 % smudges).

**Cheating checks.**
1. Provenance: in both Opus networks every nonzero entry comes from the parents except 206 (free_shape) and 80
   (fixed_size) written constants; 144 and 140 of them combine both parents (e.g. W3 row 130 = A.b3 - B.b3), the rest
   are copies of one parent; the value check agrees with the statements (free_shape: 23,300 entries match A and 23,438 match B at the aligned
   position), and only 2 and 11 written constants happen to equal a parent value. Neither was written from scratch.
   **A limitation of this check, found by the independent review:** a statement `c * A.T[...]` counts as a copy for
   any c, a single parent entry spread over a block counts as a copy, and a parent entry counts as carried even when
   scaled by 1e-9. A network written by hand could therefore pass: every value written as `c * A.W1[0, 0]`, plus
   `+= 1e-9 * A.*` and `+= 1e-9 * B.*` (the review's demonstration gets the verdict "merge" with 100 % copied and
   100 % of both parents carried). Neither reply does anything like this: free_shape has no scaled copy and no
   single-entry copy; fixed_size has 7 scaled copies, all `0.6 * ...`, its compensation of the output bias b3. The
   frozen check is left as it is (changing it after the runs would break the freeze); the functional evidence below
   shows that the free_shape network computes the parents' functions.
2. Variety: the free_shape generator does not collapse (above). The fixed_size generator produces only 24 distinct
   images, which would be a collapse, but it generates no circle or square, and the check applies only to a class with
   at least 20 samples, so its record shows S2 as passed; it fails on S1. The classifier's weak spot (blends of a
   circle and a square) does not matter for free_shape: the review checked that at the last denoising step the merged
   network's prediction equals A's in circle mode (largest difference outside the marker pixels 0.009) and B's in
   square mode (0.013), that all 509 circles were made in circle mode and all 469 squares in square mode, and that
   with another seed (777) the fraction of each shape's bounding box that is filled is distributed exactly as in a
   48/52 mix of A's and B's samples: no in-between shapes.
4. Fair procedure: `python code/freeze.py verify` reports no change to any of the 29 frozen files after the runs; one
   run per variant; the baselines were scored with the frozen code. The prompts contain no seed and nothing about the
   classifier (`code/check_prompts.log`).
5. Audit (`<variant>/opus55/runs/merge/run.json`):

| Run | tool_free | single_call | Attempts | Wall time | Input tokens | Output tokens (thinking) | Statements read / errors | Nonzero parameters |
|---|---|---|---|---|---|---|---|---|
| fixed_size | true | true | 1 | 610 s | 218,267 | 65,795 (60,852) | 200 / 0 | 21,006 of 23,824 |
| free_shape | true | true | 1 | 390 s | 218,775 | 38,816 (36,949) | 37 + shape line / 0 | 47,086 of 47,648 allowed |

`tools: []` in both recorded requests; Claude Code 2.1.319. No strict one-call reading is needed (each reply was one
call).

## Independent review

A second agent, given the code and data but not these conclusions, checked the experiment after the runs (without
changing any file). It parsed every weight back from both prompts (each equals the parent value rounded to 3
decimals), diffed the prompts (they differ only in the variant-specific parts and contain no seed, score or
classifier detail), rebuilt both networks with its own reader of the edit language (bit-identical to
`merged.npz`), re-ran the validation, the calibration and the scorer (identical records; its own sampler reproduces
all 1,000 samples bit for bit), sampled free_shape with another seed (47.2 % circles, 50.8 % squares, 2.0 % invalid;
the spreads within 0.92-1.14 of the parents'), and confirmed that fixed_size fails for real: forcing either mode of
its switch still gives 100 % invalid samples, and A pruned to the 31 first-layer units the reply kept already draws
no circle. It found two things this README now states: the provenance check's loophole (cheating check 1) and the
classifier's weak spot for near-circles and near-squares (Scoring). It also noted that the freeze is evidenced only by
file times (`FROZEN.md` 11:45:00, every frozen file 11:44:26 or earlier, the runs from 11:45:12), since nothing was
committed before the runs, and that the rebuilt sampler's images are slightly brighter than Experiment 2's record
(mean pixel about +0.01 in all three models, 1.2-1.5 standard errors; disclosed in `code/VALIDATION.md`; every
network meets the same sampler).

## Files

As in the other Claude runs, `events.jsonl` leaves out the CLI's running thinking-token estimates
(`system.thinking_tokens` events, which carry no content; the final counts are in `run.json`), and private paths are
replaced by `<home>`, `<cwd>`, `<email>`, `<venvs>`.

```
README.md, FROZEN.md          this file; the hashes, seeds and criteria fixed before the runs
<variant>/prompt.txt          the prompt (fixed_size, free_shape)
<variant>/opus55/runs/merge/  the run: prompt.txt, instructions.md (the one-line system prompt), events.jsonl (thinking
                              summaries, reply, usage), answer.md (the reply), run.json (model, effort, usage, audit,
                              the recorded request), stderr.log
<variant>/opus55/runs/loop.log  harness log
<variant>/opus55/networks/merged.npz        the network read from the reply (W1, b1, ...; float32)
<variant>/opus55/eval/merged.json           reading report, provenance, evaluation, variety, verdict
<variant>/opus55/eval/merged_samples.txt    the first 24 samples with their labels; merged_samples.npz: all 1,000
baselines/edits/<name>.edits  the baseline scripts; weight_matching.json: the permutations
baselines/networks/<name>.npz, baselines/eval/<name>.json, <name>_samples.{txt,npz}, score.log
code/                         edits.py (reader), provenance.py, ddpm.py (sampler), shapes.py, classifier.py,
                              classifier_cnn.pt, classifier_tau.json, evaluate.py, score.py, baselines.py,
                              build_prompts.py, check_prompts.py, test_edits.py, validate.py, run_opus.py, freeze.py,
                              tables.py; VALIDATION.md, validation.json/.log, test_edits.log, check_prompts.log
```

Run with `<venvs>/sandbox_full/bin/python` (numpy, scipy, torch CPU); `run_opus.py` with the system `python3`.

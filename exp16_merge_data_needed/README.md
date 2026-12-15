# Experiment 16: how much training data a merged network needs to be as good as its parents

**The question.** Two trained networks are merged into one by taking the middle of a path between them. How much
training data does that network then need until its test loss is comparable to its parents'? Experiment 15 asked
this for one pair of GPT-2s and counted steps. Here the count is training examples, the data that a method's own
training consumes is charged to it, and there are three pairs: the two TinyShakespeare GPT-2s of Theus et al. 2025
(Experiment 15's pair), their two TinyImageNet ViTs, and a pair that Theus et al. do not merge, a GPT-2 trained on
TinyShakespeare with one trained on BookCorpus. The diffusion pair of Experiment 15 is dropped. Five ways to merge:
plain weight averaging, Theus et al.'s weight matching and learned matching, and Theta-3B's latent midpoint with 0
and 100 refinement steps; training from scratch is the reference.

**The result.** For two networks trained on the same data, merging saves most of the data, and how the parents are
aligned decides how much. The weight-matching midpoint is back at the parents' loss at the first evaluation in both
same-data pairs (at most 320 sequences, at least 40 times less than training from scratch; at most 12,800 images,
at least 105 times less). Learned matching's midpoint needs no retraining at all, but its alignment training
consumes more data than weight matching plus retraining does (960 sequences and 30,720 images until its midpoint is
at the parents' level; run to the end as Theus et al. run it, 11,840 sequences and 600,576 images). The plain
average needs 13 times less than scratch for the GPT-2s and 7 times less for the ViTs. For the ViTs all of this
holds for the loss only: the parents are overfit, their test loss is met at 41 % accuracy by the merged networks
and at 38 % by training from scratch, against the parents' 46.7 %. For the two GPT-2s of different corpora the picture changes:
every weight-space midpoint needs the same 7,200 sequences to be as good as both specialists at once, 2.2 times less
than scratch, and the alignment brings no consistent benefit (which midpoint is ahead depends on the learning-rate
schedule); learned matching's alignment training, with Theus et al.'s settings, levels off 0.5 nats short on both
corpora and makes it the most expensive route. A later sweep over the hyper-parameters (see the follow-up under
`cross`) shows that the size of that cost depends on the settings (an alignment stopped after 25 to 100 steps at a
ten times higher learning rate, then retraining, is cheaper than training from scratch) but not its direction: the
alignment never shortens the retraining, so learned matching is never cheaper than weight matching for this pair. Theta's latent midpoint is never better than the plain average;
without refinement it is 1.4 to 1.7 times cheaper than training from scratch, although it starts at the loss of a
uniform guess, and with 100 refinement steps it does not reach the parents at all in two of the three pairs.

Training examples consumed until the test loss is first within 1 % of the parents' (sequences of 256 tokens or
images; median over seeds under the better of two schedules; in brackets the factor to training from scratch;
the ViT column is about the loss only, see above):

| Start | Two GPT-2s, TinyShakespeare (sequences) | GPT-2 TinyShakespeare x GPT-2 BookCorpus (sequences) | Two ViTs, TinyImageNet (images) |
|---|---|---|---|
| Training from scratch | 12,800 | 16,000 | 1,347,968 |
| Weight averaging, no alignment | 960 (13x less) | 7,200 (2.2x less) | 199,808 (6.7x less) |
| Weight matching (Theus et al.) | **320** (40x less; the first evaluation, so at most 320) | 7,200 (2.2x less) | **12,800** (105x less; the first evaluation, so at most 12,800) |
| Learned matching (Theus et al.): its alignment training + retraining its midpoint | 960 + 0 (13x less; the whole alignment run: 11,840) | 48,960 + 7,200 (3.5x **more**; the alignment training alone never gets there, so all of it is charged) | 30,720 + 0 (44x less; the whole alignment run: 600,576) |
| Theta latents, no refinement | 8,000 (1.6x less) | 11,200 (1.4x less) | 798,848 (1.7x less) |
| Theta latents, 100 refinement steps | not within 25,600 | 10,400 (1.5x less) | not within 1,999,360 |
| One parent alone (control) | 0 | from the BookCorpus parent 9,600; from the TinyShakespeare parent not reached | 0 |

![Summary: training data needed relative to training from scratch](../figures/data_needed_summary.png)

(Learned matching is drawn with the cheapest charge, up to the first evaluation at which its midpoint is at the
parents' level. The ViT panel is about the loss, not the accuracy: its right-hand column gives the top-1 accuracy
at the evaluation that first meets the loss level, as the mean over the seeds, against the parents' 46.7 %. For
learned matching that is 41.8 %, during its alignment training; its midpoint after the whole alignment run has
44.8 %.)

The same in detail: a) the test loss along each path, as the difference to the parents' level (for the pair of
different corpora the worse of the two corpora); b) the test loss while the network in the middle is trained
(median over seeds, for the ViTs' two seeds their mean; the better schedule), and of learned matching's midpoint
while its alignment is trained; in the left panel the curves rise again at the end, where the networks overfit;
c) the training data needed, one mark per seed.

![Loss along the paths, training of the midpoints and the data needed](../figures/data_needed.png)

All numbers: [`RESULTS.md`](RESULTS.md) (written by [`code/summary.py`](code/summary.py) from the records).

## The setup

The plan was written down and hashed before the retraining runs: [`FROZEN_HEADER.md`](FROZEN_HEADER.md),
[`FROZEN.md`](FROZEN.md) (52 files: the code, the parents, Theus et al.'s code, the cached data). What was changed
or added afterwards is listed under "After the plan".

**Pairs.** lambda is the weight of parent A (lambda = 1 is A), 11 points along every path.

| Setting | Parent A | Parent B | Test loss of A, B | Training data for the merged network |
|---|---|---|---|---|
| `shk` | GPT-2, TinyShakespeare, seed 0 | GPT-2, TinyShakespeare, seed 1 | 5.113, 5.133 | TinyShakespeare, 1,179 sequences |
| `cross` | GPT-2, TinyShakespeare, seed 0 | GPT-2, BookCorpus subset, seed 1 | on TinyShakespeare 5.113, 10.282; on BookCorpus 8.687, 5.054 | both: 1,179 + 2,538 sequences, half of every batch from each |
| `vit` | ViT, TinyImageNet, seed 0 | ViT, TinyImageNet, seed 42 | 2.686 (46.6 %), 2.679 (46.8 %) | TinyImageNet, 100,000 images |

All networks are Theus et al.'s checkpoints (their repository; nothing was written into it). The four GPT-2s have
one architecture (6 layers, 4 heads, width 256; 30.5 million weights), the ViTs have 8 layers, 8 heads, width 384
(9.6 million weights). `cross_same_seed` (TinyShakespeare seed 0 with BookCorpus seed 0) was measured along the two
static weight paths only.

**Paths.** `vanilla`: the average of the stored weights. `weight_matching` and `learned_matching`: Theus et al.'s
code and settings; for the ViTs their stored midpoint losses are reproduced (5.7164 here and there; 3.5484 against
3.5485). Learned matching starts from weight matching and trains its alignment: for `shk` their stored merger
(Experiment 15), for the ViTs their loop (6 epochs over the training images, batch 256), for `cross` their trainer
on a mixture of both corpora (every TinyShakespeare sequence twice, every BookCorpus sequence once, 10 epochs,
1,530 steps), which they did not run. `theta_r0`, `theta_r100`: the networks are encoded with Theta-3B, the latents
interpolated linearly and decoded, without and with 100 steps of test-time refinement of the latents.

**The measure.**

- *Training examples consumed* = gradient steps x batch (32 sequences of 256 tokens; 128 images; learned matching's
  alignment training of the ViTs uses 256).
- *Comparable to the parents*: test loss at or below 1.01 x the parents' level. `shk`, `vit`: the mean of the two
  parents. `cross`: on each corpus the loss of the parent trained on it, both at the same evaluation. Margins of
  0 % and 2 % are reported next to it.
- Every start is trained with two schedules, `recipe` (warm-up, then cosine, peak 3e-4) and `finetune` (constant
  1e-4), with the parents' optimizer settings; 3 seeds for the GPT-2s, 2 for the ViTs. A start is charged the
  smaller of the two medians. Budgets: 800 steps (`shk`), 2,400 (`cross`), 20 epochs (`vit`).
- "Median over seeds": with the ViTs' 2 seeds this is the slower of the two (with their mean, scratch would be
  1,323,008 images and the factors 103 and 6.6 instead of 105 and 6.7).
- Learned matching is charged for its alignment training: the examples consumed until its lambda = 0.5 network
  first meets the criterion (3 alignment seeds), plus the retraining of its final midpoint if that still misses it.
  This is the cheapest reading: the midpoint that needs no retraining is the one after the whole alignment run
  (370 steps = 11,840 sequences for `shk`, 93 % of training from scratch; 2,346 steps = 600,576 images for the
  ViTs, 45 %). If the midpoint never meets the criterion, the whole alignment run is charged; this case was not
  foreseen in the plan and the rule was set after the runs.
- The loss is evaluated every 10 steps up to 100, then every 25, beyond step 800 every 50 (GPT-2); every 100
  steps up to 700, then every half epoch (ViT). A count is the first evaluation at which the criterion holds;
  320 sequences and 12,800 images are the smallest counts above zero that can occur, so the factors of weight
  matching are lower bounds. The alignment training of the ViTs is evaluated every 20 steps (5,120 images).
- Controls: parent A as a start (for `cross` both parents), and a random initialization written in the re-parametrized form of
  Theus et al.'s merger, in which the two matched midpoints live (it has 35.3 instead of 30.5 million weights for
  GPT-2).

For `shk` the retraining records are Experiment 15's (same loop, schedules and seeds), read with this criterion;
only the re-parametrized control was run new.

## Results

### Two GPT-2s of one corpus (`shk`)

Level to reach: 5.123 (mean of the parents); with the 1 % margin 5.174.

| Start | Test loss at the start | Steps per seed, `recipe` | Steps per seed, `finetune` | Sequences needed | Passes over the 1,179 training sequences |
|---|---|---|---|---|---|
| Training from scratch | 10.849 | 375 / 400 / 425 | - / 800 / - | 12,800 | 10.9 |
| From scratch, merger's form | 10.849 | 375 / 350 / 375 | 750 / 775 / 800 | 12,000 | 10.2 |
| Weight averaging | 6.663 | 50 / 50 / 50 | 30 / 30 / 30 | 960 | 0.81 |
| Weight matching | 5.229 | 10 / 10 / 10 | 10 / 10 / 10 | 320 | 0.27 |
| Learned matching, aligning | 5.229 | 30 / 30 / 30 alignment steps | | 960 | 0.81 |
| Learned matching, retraining | 5.067 | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 |
| Theta, no refinement | 10.602 | 250 / 250 / 250 | 400 / 375 / 400 | 8,000 | 6.8 |
| Theta, 100 refinement steps | 10.078 | - / - / - | - / - / - | not within 25,600 | |

- The merged starts that work see less than one pass over the training set; training from scratch needs eleven.
- Charged for its alignment training, learned matching costs as much as retraining the plain average (960
  sequences) and three times as much as weight matching with retraining (320).
- The margin moves the numbers. With 0 % / 2 %: scratch 17,600 / 9,600; averaging 1,600 / 640; weight matching
  320 / 320; learned matching's alignment 1,920 / 320. Weight matching is cheapest or tied at every margin and
  scratch is 30 to 55 times more expensive than it; the plain average and learned matching's alignment change
  places (the average is cheaper at 0 %, the alignment at 2 %). Theta's unrefined midpoint needs 18,400 at 0 %
  (more than scratch) and 6,400 at 2 %.
- The level is passed, not held: every start leaves the 1 % band again within the 800 steps as it overfits the
  small corpus (the weight-matching midpoint after 300 to 525 steps, training from scratch after 700 to 725). The
  counts are the same if the level has to be held for 200 steps.
- Theta's midpoint with 100 refinement steps does not reach the parents within the 800 steps at any margin.

### Two GPT-2s of different corpora (`cross`)

Level to reach: 5.113 on TinyShakespeare and 5.054 on BookCorpus (with the 1 % margin 5.164 and 5.105), both at
once. Each parent is far from the other's corpus (8.69 and 10.28).

Every weight-space path ends exactly at the parents, and each parent is at its level on its own corpus only: the
weight-matching path at lambda = 0.9 is at 5.106 on TinyShakespeare (parent A: 5.113) and 8.08 on BookCorpus, at
lambda = 0.1 at 5.127 on BookCorpus (parent B: 5.054) and 9.61 on TinyShakespeare. Panel a of the main figure shows
the worse of the two corpora, which is why no path comes near zero there, not even at its ends. Per corpus:

![The pair of different corpora: test loss along each path, per corpus](../figures/data_needed_cross_paths.png)

Test loss on TinyShakespeare / BookCorpus in the middle of each path:

| Path | lambda = 0.5 | Remark |
|---|---|---|
| Weight averaging | 7.700 / 7.535 | |
| Weight matching | 7.145 / 6.529 | |
| Learned matching | 5.580 / 5.548 | 0.47 and 0.49 above the specialists; the three alignment seeds end at 5.579 / 5.546 |
| Theta, no refinement | 10.715 / 10.525 | a uniform guess is 10.825 |
| Theta, 100 refinement steps | 10.471 / 10.003 | |

| Start | Steps per seed, `recipe` | Steps per seed, `finetune` | Sequences needed | Passes (TinyShakespeare / BookCorpus) |
|---|---|---|---|---|
| Training from scratch on both corpora | 500 / 475 / 500 | 1,100 / 1,100 / 1,150 | 16,000 | 6.8 / 3.2 |
| From scratch, merger's form | 575 / 600 / 575 | 1,200 / 1,200 / 1,200 | 18,400 | 7.8 / 3.6 |
| Weight averaging | 225 / 225 / 225 | 375 / 400 / 400 | 7,200 | 3.1 / 1.4 |
| Weight matching | 225 / 225 / 225 | 400 / 400 / 350 | 7,200 | 3.1 / 1.4 |
| Learned matching, aligning | never within 1,530 alignment steps | | 48,960 | 10 epochs of the mixture |
| Learned matching, retraining | 225 / 225 / 225 | 325 / 325 / 325 | 7,200 | 3.1 / 1.4 |
| Theta, no refinement | 350 / 350 / 375 | 725 / 700 / 750 | 11,200 | 4.7 / 2.2 |
| Theta, 100 refinement steps | 300 / 325 / 325 | 625 / 625 / 625 | 10,400 | 4.4 / 2.0 |
| The BookCorpus parent alone | 300 / 325 / 300 | 625 / 625 / 625 | 9,600 | 4.1 / 1.9 |
| The TinyShakespeare parent alone | - / 350 / - | - / - / - | not reached | |

- **Merging still helps, by a factor of 2.2, and the alignment brings no consistent benefit.** The three
  weight-space midpoints start at very different losses (7.7, 7.1, 5.6) and need the same 225 steps under
  `recipe`; under `finetune` the learned-matching midpoint is somewhat ahead (325 against 350 to 400); under a
  third schedule the plain average is ahead (below).
- **Learned matching's alignment levels off half a nat above the specialists.** Its midpoint is far better than
  the other two (5.58 / 5.55 against 7.15 / 6.53 for weight matching), but with Theus et al.'s settings (10 epochs)
  the alignment training stops improving there in all three seeds. Whether longer or different alignment training
  would close the gap was not tested. Charged for all of its 48,960 sequences it is 3.5 times more expensive than
  training one network from scratch on both corpora; charged only up to the checkpoint that was kept (step 1,250,
  the lowest validation loss), 40,000 + 7,200, it is 3.0 times more expensive.
- **The BookCorpus parent alone is nearly as good a start as a merge**: it learns TinyShakespeare in 300 steps
  without losing BookCorpus (9,600 sequences, 1.3 times the merge's). The TinyShakespeare parent misses the
  criterion narrowly: while it learns BookCorpus, its TinyShakespeare loss rises (5.113 at the start, 5.15 after
  200 steps, 5.83 after 2,400), because it keeps training on the small corpus it was already fitted to, and the
  two conditions hold at neighbouring evaluations only (at step 350 BookCorpus is 0.006 to 0.011 nats short, at
  step 375 TinyShakespeare). With the 2 % margin it gets there in 300 steps. The test sets are 70 and 140
  sequences; differences of 0.01 nats should not be read as more than that.
- **Theta's midpoints are the slowest merges under the two planned schedules** (10,400 and 11,200 sequences) but
  here both are faster than training from scratch, also the refined one, unlike in `shk`.
- Margins of 0 % / 2 %: scratch 20,800 / 13,600; the three weight-space midpoints 9,600 / 5,600 each; Theta
  13,600 / 9,600 and 12,800 / 8,000; the BookCorpus parent 12,000 / 8,000; learned matching's alignment never at
  any of the three margins.
- The retrained networks end better than the specialists on both corpora (about 5.04 / 4.96): one network trained
  on both corpora beats each parent on its own corpus, so "as good as the parents" is not a high bar here.
- `cross_same_seed`: with the same seed for both parents the plain average's path is smooth (7.70 / 7.54 in the
  middle becomes 6.51 / 6.20) and weight matching does not improve it (6.58 / 6.18).

**Without the warm-up the plain average is ahead (added after the runs).** That three midpoints with such
different starting losses need exactly 225 steps suggested that the 120 warm-up steps of `recipe` decide the count.
A third schedule, constant 3e-4 without warm-up, was therefore run for every start except the re-parametrized
control (3 seeds; not part of the plan, not in the main table):

| Start | Steps per seed, constant 3e-4 | Sequences (median) |
|---|---|---|
| Training from scratch | 450 / 475 / 475 | 15,200 |
| Weight averaging | 175 / 175 / 175 | 5,600 |
| Weight matching | 275 / 275 / 325 | 8,800 |
| Learned matching, retraining | 300 / 275 / 300 | 9,600 |
| Theta, no refinement | 350 / 350 / 325 | 11,200 |
| Theta, 100 refinement steps | 300 / 275 / 300 | 9,600 |
| The BookCorpus parent alone | 275 / 225 / 250 | 8,000 |
| The TinyShakespeare parent alone | 300 / 350 / 325 | 10,400 |

The tie was the warm-up's. Without it the plain average is the fastest start (2.7 times less than scratch under the
same schedule) and the two aligned midpoints are slower than it although they start at a lower loss. This is not
evidence that alignment hurts: at 3e-4 from the first step the aligned midpoints are thrown back (after 10 steps
the learned-matching midpoint is at 6.58 / 6.67, up from 5.58 / 5.55, and the weight-matching midpoint's
BookCorpus loss at 7.07, up from 6.53), while the plain average drops from 7.70 / 7.53 to 5.79 / 5.92; at 1e-4
they are not. The re-parametrized form in which the aligned midpoints live seems to tolerate the high rate less
well; its random-initialization control was not run under this schedule, and under `recipe` it is slower than
the plain form in this pair (18,400 against 16,000) but not in `shk` (12,000 against 12,800). Across the three
schedules the order of the three midpoints is: tie; learned matching ahead; plain average ahead. Under this
schedule the TinyShakespeare parent gets there too, and Theta's refined midpoint ties with learned matching's.
What no schedule changes for this pair: a merge saves a factor of two to three, not of ten to a hundred.

#### Follow-up: is learned matching's cost an artefact of the hyper-parameters?

Asked after the runs, and tested with a sweep whose grid and rules were written down before it started
([`code/lm_sweep.py`](code/lm_sweep.py); all tables in [`lm/cross/sweep/RESULTS.md`](lm/cross/sweep/RESULTS.md)).
The measure is unchanged. Three things could have made the charge of 56,160 sequences too high.

**The retraining schedule.** Eight more schedules (peak learning rate 3e-4, 6e-4 or 1e-3; 0, 30 or 120 warm-up
steps; constant afterwards) for training from scratch and for the three weight-space midpoints, the same grid for
all; the two schedules fastest at seed 0 got all three seeds.

| Start | Frozen runs (better of two schedules) | Best of all eleven schedules | Sequences | Against scratch |
|---|---|---|---|---|
| Training from scratch | 500 steps | 300 steps (1e-3, 120 warm-up steps) | 9,600 | |
| Weight averaging | 225 | 150 (6e-4, no warm-up) | 4,800 | 2.0 times less |
| Weight matching | 225 | 150 (6e-4, 30 warm-up steps) | 4,800 | 2.0 times less |
| Learned matching, final midpoint | 225 | 150 (6e-4, 30 warm-up steps) | 4,800 (retraining only) | |

Every start gains from a tuned schedule, scratch included, so the factor of about 2 between the midpoints and
scratch stays. The three midpoints still tie, on every seed. The curves show why: under the best schedule every
midpoint is at about 5.26 / 5.28 after 50 steps, whether it started at 7.70 / 7.54 (plain average) or at
5.53 / 5.52 (200 alignment steps), and they are indistinguishable from there on. The head start that the
alignment buys is used up within the first 50 steps of retraining.

**The alignment's learning rate and its decay.** Theus et al.'s 3e-4 is far from the fastest: at 3e-3 the midpoint
is at 5.59 / 5.56 after 100 alignment steps, which the frozen run reached only at its end (5.58 / 5.55 after 1,530
steps). Run for the full 1,530 steps at 3e-3 without decay, the alignment gets lower than before, 5.40 / 5.43 at
best, and is then flat: still 0.3 nats above the specialists (5.11 / 5.05). The alignment alone does not reach
them with these settings either.

**Charging the whole alignment run.** The cheapest way to use learned matching is to stop the alignment early and
retrain. With the alignment at 3e-3 and the best retraining schedule:

| Alignment | Midpoint loss | Alignment + retraining (steps) | Sequences | Against scratch (9,600) | Against weight matching (4,800) |
|---|---|---|---|---|---|
| none: weight matching | 7.145 / 6.529 | 0 + 150 | 4,800 | 2.0 times less | |
| 25 steps | 5.887 / 5.797 | 25 + 150 | 5,600 | 1.7 times less | 1.2 times more |
| 50 steps | 5.716 / 5.612 | 50 + 150 | 6,400 | 1.5 times less | 1.3 times more |
| 100 steps | 5.593 / 5.564 | 100 + 150 | 8,000 | 1.2 times less | 1.7 times more |
| 200 steps | 5.528 / 5.522 | 200 + 150 | 11,200 | 1.2 times more | 2.3 times more |
| frozen run, as Theus et al. run it | 5.580 / 5.548 | 1,530 + 150 | 53,760 | 5.6 times more | 11 times more |

So the size of the factor was an artefact, its direction was not. "3.5 times more than scratch" follows from
charging the alignment run at its published length and learning rate; an alignment of 25 to 100 steps at a higher
rate, followed by retraining, is cheaper than training from scratch. But no amount of alignment shortens the
retraining (150 steps after 0, 25, 50, 100 and 1,530 alignment steps), so every sequence spent on the alignment
is added on top, and learned matching is never cheaper than weight matching for this pair.

Limits of the sweep: one alignment seed and one alignment learning rate per stopping point (the one with the
lowest midpoint loss there, 3e-3 throughout, which is the edge of the grid); the retraining grid was selected on
seed 0; evaluations are 25 steps apart, so differences below 800 sequences are not resolved; batch size, weight
decay and the range the interpolation weight is drawn from were not varied.

### Two TinyImageNet ViTs (`vit`)

Level to reach: test loss 2.682 (mean of the parents), with the 1 % margin 2.709.

| Start | Test loss, accuracy at the start | Steps per seed, `recipe` | Steps per seed, `finetune` | Images needed | Passes over the 100,000 training images | Accuracy when the loss is first met |
|---|---|---|---|---|---|---|
| Training from scratch | 5.371, 0.6 % | 10,141 / 10,531 | 14,821 / 14,041 | 1,347,968 | 13.5 | 38 % |
| From scratch, merger's form | 5.371, 0.6 % | 9,751 / 10,531 | 14,821 / 14,041 | 1,347,968 | 13.5 | 38 % |
| Weight averaging | 5.716, 0.5 % | 1,561 / 1,951 | 1,561 / 1,561 | 199,808 | 2.0 | 41 % |
| Weight matching | 3.548, 27.5 % | 200 / 200 | 100 / 100 | 12,800 | 0.13 | 41 to 42 % |
| Learned matching, aligning | 3.560, 27.3 % | 120 / 120 / 100 alignment steps | | 30,720 | 0.31 | 41 to 42 % |
| Learned matching, retraining | 2.534, 44.8 % | 0 / 0 | 0 / 0 | 0 | 0 | 44.8 % |
| Theta, no refinement | 7.197, 0.5 % | 6,241 / 6,241 | - / - | 798,848 | 8.0 | 38 % |
| Theta, 100 refinement steps | 16.744, 0.6 % | - / - | - / - | not within 1,999,360 | | |

- Weight matching with retraining is the cheapest route (12,800 images, the first evaluation), learned matching
  costs 2.4 times as much for its alignment and then needs nothing, the plain average needs two passes over the
  data, training from scratch 13.5.
- Margins of 0 % / 2 %: scratch 1,397,888 / 1,248,128; averaging 199,808 / 199,808; weight matching 25,600 /
  12,800; learned matching's alignment 35,840 / 20,480. The factor of weight matching over scratch is 55 to 105
  across the margins. One alignment seed misses the 1 % level at step 100 by 0.0002; had it passed, learned
  matching would be charged 25,600 images.
- **The loss criterion is a low bar for this pair, and accuracy tells more.** The parents are overfit (99.9 %
  accuracy on their training images), so their test loss is high for their accuracy: training from scratch meets
  it at 38 % accuracy, 8 points below the parents. In accuracy no start is at the parents' level when it meets the
  loss criterion. The plan's secondary measure (accuracy at least 0.99 x the parents' mean, 46.2 %) is met by no
  start in the median: the weight-matching midpoint under `finetune` meets it in one of two seeds (after 1,561
  steps), the learned-matching midpoint in one of two (after 700), the others never; the runs end 2 epochs after
  the loss level is met, so the measure is cut short by design. The best accuracies of these short runs, read on
  the test set, are 46.1 to 46.6 % and 46.2 % for the weight-matching and learned-matching midpoints under
  `finetune` and 45.0 to 45.7 % for the plain average.
- **This experiment's recipe does not hold the parents' level either.** Parent A trained on drops to 45 to 46 %
  under `finetune` and to 42 to 43 % under `recipe`, and its loss leaves the 1 % band. "As good as the parents"
  is therefore a level that is passed, and the merged networks end about where a parent ends that is trained on
  with the same recipe.
- **Training from scratch with this experiment's recipe does not reproduce the parents.** One run with their
  schedule (150 epochs) peaks at 41.4 % accuracy, 5 points below them: their augmentation is not documented in the
  repository and the one used here (random crop, flip, one cut-out square) is evidently weaker. In accuracy the
  two matched midpoints therefore reach, within one to two and a half passes over the data (the plain average
  within about four), a level that this recipe did not reach from scratch in that one run; the factor over
  scratch in the table holds for the loss only.
- **Theta does not carry the ViTs** (nor, without refinement, the GPT-2s: their round trip is at 10.05 and 9.25
  nats, near a uniform guess; with 100 refinement steps at 5.45, against 5.11 and 5.13). Encoded and decoded
  without any interpolation, parent A drops from 46.6 % to
  17.9 % accuracy (38.5 % with 100 refinement steps), parent B to 14.6 % (35.8 %). In the middle of the latent
  path the loss is 7.2 without refinement and 16.7 with it; a uniform guess over the 200 classes is 5.3. The
  unrefined midpoint still retrains faster than a random initialization (8.0 against 13.5 passes) and ends at the
  same accuracy as training from scratch (41 %). The refined midpoint is worse than a random initialization: its
  loss stays above the level for the whole 20 epochs (lowest 2.72), and with the 2 % margin it needs 1.75 million
  images where training from scratch needs 1.25 million.

## After the plan

- **Theta path of the ViTs, a fix.** The frozen `theta_paths.py` scored the decoded ViTs in the Theta environment,
  whose transformers version names the ViT's weights differently, and failed at the first evaluation. It now only
  writes the decoded networks out and [`code/vit_theta_eval.py`](code/vit_theta_eval.py) scores them in the other
  environment. What is decoded is unchanged. This is the one frozen file that changed (`freeze.py verify`).
- **A third schedule for `cross`** (constant 3e-4, no warm-up; [`code/lm_retrain_posthoc.py`](code/lm_retrain_posthoc.py)),
  run after the tie of the three weight-space midpoints had been seen. It is reported separately and does not
  enter the main table.
- **A hyper-parameter sweep for `cross`** ([`code/lm_sweep.py`](code/lm_sweep.py)), run at the user's request
  after the results were known: learning rate and decay of the alignment training, eight more retraining
  schedules, and alignment stopped early. Its grid and selection rules are in the script's header and were written
  before it ran. It is reported in its own section and does not enter the main table or the figures.
- **Passes over the training set** and the tables and figures as such were written after the runs.
- **Conventions set after the runs:** what learned matching is charged when its midpoint never meets the criterion
  (the whole alignment run); the median of two seeds (the slower one); which schedule is shown when neither
  reaches in the median (the one in which more seeds reach).
- **Parents as starts:** the plan lists "the parents"; for `shk` and `vit` only parent A was run.
- The ViT runs use 2 seeds and a 20-epoch budget; an earlier draft of the plan had 3 seeds and more epochs. This
  was decided before the freeze, for time.
- `lape/vit_vectors.npz` (the layer-position vectors of the ViT) is missing from the hash list; only the GPT-2
  one is in it.
- The numbers that the plan lists as seen for the alignment training of `cross` (up to step 150) and for the ViT
  pilot (300 steps from the weight-matching midpoint) come from a first launch and a test that were stopped; the
  stored logs are those of the restarted runs, which is why the log line of step 150 is later than the hashes.

## Independent review

A separate agent, given the code, the records and the write-up but not the reasoning behind them, recomputed every
number with its own scripts and read the training loops, the measure and Theus et al.'s interpolation functions.
All table values, factors and figure marks it checked reproduce; it found no bug in the loops (the count
steps x batch is exact, only training splits feed gradients, the early stop cannot cut a count), in the measure, or
in the direction of lambda. Its objections were to the wording and to undisclosed conventions, and are worked into
the text above: the factors of weight matching are first-evaluation counts and vary with the margin; learned
matching's charge is the cheapest reading; "the alignment does not matter" for the pair of different corpora was
too strong, and the third schedule shows an intolerance of the high learning rate, not a harm of alignment; the
TinyShakespeare parent's failure is a near miss; the ViT factors hold for the loss only and the secondary accuracy
measure had not been reported; Theta's unrefined midpoints have no control; the level is passed and not held.
Small corrections: the ViT level (2.682), the starting accuracy of the scratch run, the evaluation grid beyond
step 800, and the items now listed under "After the plan".

## Limits

- One pair per setting, small networks, small data sets. The factors are for these pairs.
- **The unit is examples consumed, not unique examples needed.** A merged start that needs less than one pass has
  seen each of its examples once; whether it would also get there with a fixed small subset used repeatedly was
  not tested. Learned matching's alignment and weight matching's token frequencies use the training data as well;
  the former is charged, the latter (a count of which tokens occur) is not.
- **The counts are first evaluations.** 320 sequences and 12,800 images are the resolution of the evaluation grid,
  so "weight matching: 320" means at most 320.
- **The level is the parents' test loss, read on the test set**, with a margin chosen knowing Experiment 15's
  curves for `shk` and two ViT pilots (the weight-matching midpoint at 2.69 after 100 steps, which passes the 1 %
  level and not the 0 % one, and the first 100 alignment steps); the 0 % and 2 % columns show what hangs on it.
  For `shk`, training from scratch and Theta's unrefined midpoint change places at 0 %.
- **The measure is a first passage.** With these recipes the level is not held: the networks overfit the small
  corpus (`shk`) or lose accuracy (ViT) when trained on.
- **Training from scratch is the better of the same two schedules, not a tuned baseline.** A schedule made for a
  short run from a random start might need less; the factors are relative to this menu.
- **Theta's unrefined midpoints start at the loss of a uniform guess** (10.6; 10.7 / 10.5; 7.2). That they
  retrain 1.4 to 1.7 times faster than a random initialization may be due to the parents' content or merely to
  the statistics of the decoded weights; no control separates the two (for example the decoding of random
  latents).
- **Each start gets the better of two schedules.** This favours no start by construction, but the menu is small:
  `recipe` begins with a warm-up, which costs a good start steps it would not need. For `cross` this decided the
  tie of the three weight-space midpoints (see the third schedule there); for `shk` and `vit` the merged starts
  were already fastest under the schedule without warm-up.
- **ViT: the recipe is not the parents'** (see above), and the test set is the set the parents' checkpoints were
  selected on (TinyImageNet's `valid`; there is no other labelled split).
- **`cross`: the mixture is one choice** (half of every batch from each corpus; the alignment training sees
  TinyShakespeare twice per epoch). Other mixtures would change the counts, and the TinyShakespeare parent's
  failure is a statement about this mixture and these schedules.
- Theta: one seed of the refinement, linear interpolation of the latents only (Experiment 15 tried variants for
  `shk`; none helped).

## Files

| Path | Content |
|---|---|
| [`FROZEN_HEADER.md`](FROZEN_HEADER.md), [`FROZEN.md`](FROZEN.md) | The plan and the hashes |
| [`RESULTS.md`](RESULTS.md) | All tables |
| `code/cfg.py`, `data.py`, `lm.py`, `vit.py`, `vit_train.py` | Paths, cached data, model and evaluation helpers, the ViT training loop |
| `code/lm_paths.py`, `vit_paths.py` | Weight-space paths and learned matching's alignment training (Theus et al.'s code), midpoints |
| `code/theta_latents.py`, `theta_paths.py`, `vit_theta_eval.py` | Theta latents, latent paths, scoring of the decoded ViTs |
| `code/lm_retrain.py`, `vit_retrain.py`, `vit_scratch.py`, `lm_retrain_posthoc.py` | The retraining runs |
| `code/lm_sweep.py`, `lm/cross/sweep/` | The hyper-parameter sweep for `cross`: script, records, logs and its `RESULTS.md` |
| `code/summary.py`, `freeze.py` | Tables; hashes |
| `lm/cross/`, `lm/cross_same_seed/`, `lm/shk/` | `curves_weights.json`, `curves_theta.json`, `learned_steps.json`, `retrain/*.json`, `retrain_posthoc/*.json`, logs |
| [`../figures/data_needed_summary.png`](../figures/data_needed_summary.png), [`../figures/data_needed.png`](../figures/data_needed.png), [`../figures/data_needed_cross_paths.png`](../figures/data_needed_cross_paths.png) | The figures (also as PDF) |
| `vit/` | The same for the ViTs, and `scratch/` (the 150-epoch run) |
| `theta/`, `lape/` | Logs of the Theta encodings; the layer-position vectors Theta needs |
| [`../exp15_theta_loss_barrier/gpt2/`](../exp15_theta_loss_barrier/gpt2) | The records of `shk` |
| [`../figures/data_needed.py`](../figures/data_needed.py) | The figure |

The networks themselves (midpoints, latents) are in a cache outside the repository and are rebuilt by the scripts.
In the logs `<home>` and `<venvs>` stand for local paths.

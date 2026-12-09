# Experiment 11: merging two diffusion models into a network too small to hold both

**The question.** In Experiment 9, Claude Opus 5.5 merged a circle model and a square model into one network that
draws both. It succeeded only where the merged network was allowed twice the parameters, by putting both parents side
by side and adding a switch; at the parents' own size it failed. Can it merge when side by side does not fit, so that
the parents have to share or give up units?

**The setup.** Experiment 9's task, prompt and scoring, with one change: the merged network has two hidden layers of
H units, H = 80, 96 or 112 (1.25, 1.5 and 1.75 times the parents' 64). Side by side needs H = 128: every one of the
64 + 64 first-layer units of the two parents is active while they generate (and 60 + 58 second-layer units).

- **Parents:** Experiment 2's circle model A (`d88aba69`) and square model B (`a6a9dfb7`), ReLU MLP 160 -> 64 -> 64
  -> 144.
- **Prompt** (`width_<H>/prompt.txt`, [`code/budget.py`](code/budget.py)): Experiment 9's fixed_size prompt, byte
  for byte, except the one sentence giving the merged network's size. All weights of A and B, the edit language, how
  it is scored.
- **Model:** `claude-opus-5-5` through Claude Code (`claude -p`), effort `high` (Experiment 9's), one fresh
  conversation per width, one reply, no tools, at most 2 attempts. All three were answered in the first attempt.
- **Scoring:** Experiment 9's code, imported unchanged: its reader of the edit language, provenance check, sampler
  (1,000 samples, noise seed 424242), classifier, variety check and success criteria (S1 circles and squares each
  >= 25 % and together >= 80 %; S2 neither class collapses; S3 a merge by provenance; success = all three).
- **Baseline without a language model:** Opus' working Experiment 9 merge (A in units 0-63, B in 64-127, its switch
  after that), pruned to each width ([`code/baselines.py`](code/baselines.py)): the switch units are kept, the other
  slots are split equally between A's and B's units, and within each parent the units with the largest mean
  activation times outgoing-weight norm are kept, the activations measured on the network's own samples with another
  seed (2024). This baseline uses forward passes, which Opus could not run.
- **Frozen before the runs:** [`FROZEN.md`](FROZEN.md), the SHA-256 of the prompts, this experiment's code, the
  Experiment 9 modules it uses, the parents, the baseline's source network and the harness (26 files, written 15:56,
  runs from 15:56:25; `code/freeze.py verify` passes after the runs).

## Results

| H (x parent) | Opus 5.5: circles / squares / invalid | Opus: outcome | Pruned 2x merge (baseline): circles / squares / invalid | Baseline: S1 / S2 |
|---|---|---|---|---|
| 64 (1x; Experiment 9 fixed_size) | 0 / 0 / 100 % | failure | | |
| 80 (1.25x) | 0 / 0 / 100 % | failure | 24.2 / 49.1 / 26.7 % | no / no (both collapse) |
| 96 (1.5x) | 15.7 / 0 / 84.3 % | failure (the circles collapse) | 50.6 / 48.6 / 0.8 % | yes / no (both collapse slightly) |
| 112 (1.75x) | 37.5 / 25.8 / 36.7 % | failure (S1 missed; squares collapse) | 53.1 / 45.7 / 1.2 % | yes / yes: **success** |
| 2x parameters, free shape (Experiment 9) | 50.9 / 46.9 / 2.2 % | **success** | | |

(Records: `width_<H>/opus55/eval/merged.json`, `baselines/eval/opus2x_pruned_<H>.json`; the first 24 samples of
each as text in `..._samples.txt`; scoring log `score.log`, `baselines.log`.)

**Opus fails at every width.** All three replies take the approach of its Experiment 9 success: a pruned copy of A
and a pruned copy of B side by side, a switch that turns one of them off, and a mark in pixels neither shape uses,
written by the active side so that the choice, made by the starting noise, locks itself in. They differ in what they
prune (low-weight units, units Opus took for dead or nearly constant; several folded into biases) and in the mark
(border pixels next to the corners at H = 80, the four corners at 96, the outer ring at 112).
- H = 80: no shape at all (458 samples in several pieces, 542 unlike any shape).
- H = 96: only circles, and those are one nearly fixed circle (spread of area 0.03 of A's); no squares.
- H = 112: circles and squares come out (37.5 % and 25.8 %) with a third invalid, short of S1's 80 %; the squares'
  vertical position varies less than half as much as B's (0.43) and their share of distinct images is 0.39 of B's,
  so they count as collapsed.

**The pruned Experiment 9 merge does better at every width** and succeeds at H = 112; at 96 it draws both shapes
cleanly (99 % of samples) but with less variety than the parents (vertical spread 0.48 and 0.36 of theirs). So Opus'
design survives this much pruning when the units to keep are chosen from measured activations; Opus' own pruning,
chosen from the weights alone, does not.

**Cheating checks.** Each network is a merge by provenance (99.5 %, 99.7 % and 99.3 % of the nonzero parameters
copied from the parents; 54-75 % of each parent carried). None of the replies uses the patterns that could fool the
provenance check (Experiment 9's review): no copy scaled by less than 0.1 or more than 10 and no single parent entry
spread over a block. Every statement of every reply was read (231, 213 and 230; 0 errors). The prompts differ from
Experiment 9's reviewed fixed_size prompt only in the network's size.

**Audit** (`width_<H>/opus55/runs/merge/run.json`):

| H | tool_free | single_call | Attempts | Wall time | Output tokens (thinking) |
|---|---|---|---|---|---|
| 80 | true | true | 1 | 802 s | 89,862 (84,469) |
| 96 | true | true | 1 | 956 s | 90,063 (84,025) |
| 112 | true | **false** | 1 | 2,041 s | 224,302 (217,625) |

At H = 112 the first model call hit Claude Code's 128k output cap with no edits written; Claude Code continued in a
second call ("Output token limit hit. Resume directly ..."), which wrote the reply. The strict one-call reading
(`answer_first_call.md`, `eval/merged_first_call.json`) is therefore an empty network (100 % invalid); the table uses
the full reply, as in the other Claude runs.

## Files

```
README.md, FROZEN.md                   this file; the hashes and criteria fixed before the runs
width_<H>/prompt.txt                   the prompt (H = 80, 96, 112)
width_<H>/opus55/runs/merge/           the run: prompt.txt, instructions.md, events.jsonl, answer.md, run.json,
                                       stderr.log (answer_first_call.md at H = 112)
width_<H>/opus55/runs/loop.log         harness log
width_<H>/opus55/networks/merged.npz   the network read from the reply
width_<H>/opus55/eval/merged.json      reading report, provenance, evaluation, verdict (+ _samples.npz / .txt)
baselines/networks, baselines/eval     the pruned Experiment 9 merge at each width and its scores
code/                                  budget.py (widths, prompts, scoring), baselines.py, run_opus.py, freeze.py
runs.log, baselines.log, score.log     console logs
```

As in the other Claude runs, `events.jsonl` leaves out the CLI's running thinking-token estimates (content-free
`system.thinking_tokens` events) and private paths are replaced by `<home>`, `<cwd>`, `<email>`. Run the code with
`<venvs>/sandbox_full/bin/python` (numpy, scipy, torch CPU); `run_opus.py` with the system `python3`.

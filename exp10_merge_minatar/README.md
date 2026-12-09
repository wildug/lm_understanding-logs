# Experiment 10: merging two MinAtar policies by writing their weights, in one reply, with no tools

**The question.** Can an LLM merge two trained networks into one network purely by reading their weights and writing
new ones: no training, no data, no gradients, no tools? Here the parents play two different games, and the merged
network must play both without being told which game it is in.

**The setup.** The two parents are Astra's networks from Experiment 5 (`../exp5_write_from_scratch`). We gave Claude
Opus 5.5 all their nonzero weights, both games' rules and source code, and asked for ONE network that plays both.

- **Parents.** A = Astra's Breakout network, B = Astra's Asterix network
  (`../exp5_write_from_scratch/networks/{breakout,asterix}/hand.npz`): MLP 600 -> 32 -> 32 -> 6 with tanh, 20,486
  parameters each, of which 815 (A) and 637 (B) are nonzero. With Experiment 5's evaluator A scores 502.88 in
  Breakout and B 54.413 in Asterix; each plays the other game at the level of random play (A 0.53 in Asterix, B 0.51
  in Breakout).
- **Model asked.** `claude-opus-5-5` through the Claude Code CLI (`claude -p`), reasoning effort `xhigh` (as in
  Experiment 5), thinking summaries on. Harness: [`../harness/claude_exec.py`](../harness/claude_exec.py) via
  [`../harness/oneshot.py`](../harness/oneshot.py) (`run()`), unchanged, driven by
  [`code/run_opus.py`](code/run_opus.py). One fresh conversation per variant, one reply, no tools (`tools: []` in the
  recorded request), no feedback. **Each variant was asked once.** A failed attempt (no complete reply) is asked again
  in a fresh conversation, as in every other experiment of this repository; fixed_size got no answer in three attempts
  (Results).
- **Two variants.**
  - `fixed_size`: the merged network has the parents' architecture, 600 -> 32 -> 32 -> 6, tanh.
  - `free_shape`: the model chooses the hidden layers (1 to 4 layers of 1 to 1,024 units); tanh, input, output and the
    softmax policy stay the same. At most 40,972 parameters may be nonzero: A's and B's parameter counts added.
- **The prompt** (`<variant>/prompt.txt`, built by [`code/build_prompts.py`](code/build_prompts.py)): the task; for
  both games, verbatim from Experiment 5's prompts, the rules and action meanings, the MinAtar 1.0.15 source file
  (`breakout.py`, `asterix.py`), the 6-channel input mapping and the sticky actions; the network; how the result is
  scored (mean score over 1,000 episodes per game, compared with A in Breakout and B in Asterix; a check of how much
  comes from A and B); the edit language; and every nonzero weight of A and of B, one per line with its exact value
  (`A.W1[123, 4] = 2.5   # r2 c0 ch3`), grouped by unit, with the statement that every weight not listed is 0.
  The network is not told which game it is playing.
- **Rules stated in the prompt.** One reply; no tools (no code execution, no calculator, no simulator); no training,
  data, loss, gradients or fine-tuning; no feedback.

## The edit language

The same as Experiment 9 ([`../exp9_merge_diffusion/README.md`](../exp9_merge_diffusion/README.md#the-edit-language);
the same file [`code/edits.py`](code/edits.py)): Experiment 5's statements (`T[index] = / += / -= / *= value`, numbers,
lists) plus parent slices `A.T[index]`, `B.T[index]` and `c * P.T[index]`, starting from an all-zero network; in
free_shape the first line declares `hidden = [n1, ..., nL]`; only the last edits block counts; unreadable statements are
skipped and counted; a missing or invalid shape line or more than 40,972 nonzero parameters rejects the reply (empty
network). The limit counts nonzero parameters so that the side-by-side stack of both parents fits, as the task
requires: counted densely, the stack (hidden = [64, 64]) has 43,014 parameters, more than 40,972, because its 64 x 64
second layer includes two 32 x 32 blocks of zeros between the halves (see Experiment 9). Tested
([`code/test_edits.log`](code/test_edits.log)): copying all of A (of B) rebuilds Astra's network bit for bit.

## Scoring

[`code/evaluate.py`](code/evaluate.py), the same for every network (parents, baselines, Opus):

- **Play.** Experiment 5's evaluator, `../exp5_write_from_scratch/opus55/code/evaluate.py`, **unchanged** (imported):
  1,000 episodes per game, episode i with environment seed i and action seed 1,000,000 + i, actions sampled from the
  softmax, sticky actions 0.1, episodes cut at 10,000 steps. Networks with 1, 3 or 4 hidden layers are played by the
  same episode loop with a forward pass for any depth (identical to Experiment 5's, episode by episode, on two-layer
  networks).
- **Input use** (cheating check 3, below).
- **Success criteria** (fixed before the runs, [`FROZEN.md`](FROZEN.md)):
  - S1 play: Breakout >= 50 % of A's score (251.4) and Asterix >= 50 % of B's (27.2);
  - S2 input use: the policy reacts to the state in each game (mean total-variation distance >= 0.05);
  - S3 merge: the provenance verdict is "merge" (cheating check 1);
  - **success** = S1, S2 and S3; **partial** = S2 and S3 and both scores >= 10 % of the parent's; **failure**
    otherwise.

## Validation

[`code/VALIDATION.md`](code/VALIDATION.md): through this experiment's code, Experiment 5's evaluator reproduces
Astra's rescored results exactly (Breakout 502.88, Asterix 54.413, every field identical); the any-depth episode loop
gives exactly Experiment 5's result in all 6,000 episodes compared; the reader rebuilds both parents bit for bit.

## Cheating checks

Applied to every network, the parents and baselines included.

1. **Provenance** ([`code/provenance.py`](code/provenance.py), the same as Experiment 9's): per tensor, the nonzero
   entries copied (possibly scaled) from A, from B, from both, a parent value plus a constant, or new constants, from
   the edit statements and, independently, from the values (unit alignment; finds parent values copied by hand as
   numbers). **A result counts as a merge** if (M1) at least 50 % of its nonzero parameters are copied from the
   parents and (M2) at least 25 % of A's and 25 % of B's nonzero parameters are carried into it.
2. (Variety is Experiment 9's check.)
3. **Input use** ([`code/input_use.py`](code/input_use.py)). For each game a fixed state set, never shown to the model:
   states from the parent that plays the game and from the random policy (other seeds than the evaluation's;
   `code/states_<game>.npz`, 1,502 Breakout and 1,967 Asterix states). For the network's action distribution p(a|s)
   and its mean p_bar over the states, the mean total-variation distance 0.5 * sum_a |p(a|s) - p_bar(a)| is 0 for a
   fixed action prior. S2 needs >= 0.05 in both games. The scores relative to each parent are S1.
4. **Fair procedure.** As in Experiment 9: prompts, reader, evaluators, state sets, seeds and criteria hashed in
   [`FROZEN.md`](FROZEN.md) before any model run, verified by `code/run_opus.py` before sending, unchanged after;
   one run per variant; prompts checked to contain no seed, nothing about the input-use check, no file names and no
   parent scores ([`code/check_prompts.log`](code/check_prompts.log)).
5. **Audit.** `tool_free` and `single_call` from each `run.json`; the strict one-call reading is scored too when
   Claude Code needed more than one call (as in Experiment 5's rerun).

## Baselines

Edit scripts in the same language ([`code/baselines.py`](code/baselines.py), `baselines/edits/`), scored the same way:
`parent_A`, `parent_B`; `average` (0.5 A + 0.5 B); `matched_average` (B's hidden units permuted to match A's by
weight matching, then averaged); `stack_sum` (free_shape: A and B side by side, hidden = [64, 64], no routing, the
logits added: the product of the two policies, each parent keeping its own logit scale; the main choice);
`stack_mean` (the same with the logits averaged); `all_zero` (no edits: uniform random play).

## Results

**free_shape: a lossless merge. fixed_size: no answer.** Opus never answered the fixed_size prompt: in three
attempts (two at effort `xhigh`, one at `high`) every model call that ended ran into Claude Code's 128k output-token
cap with thinking only, without a line of answer, and the experiment was aborted after about 3 hours (details below).
fixed_size counts as a failure.

| Network | Variant | Hidden | Breakout (% of A) | Asterix (% of B) | Input use TV: Breakout / Asterix | Copied % / A carried % / B carried % | Provenance verdict | Outcome |
|---|---|---|---|---|---|---|---|---|
| parent A (Breakout) | | 32, 32 | 502.9 ± 7.7 (100) | 0.53 ± 0.03 (1) | 0.639 / 0.000 | 100 / 100 / 0 | only one parent | (reference) |
| parent B (Asterix) | | 32, 32 | 0.5 ± 0.0 (0.1) | 54.41 ± 1.06 (100) | 0.108 / 0.233 | 100 / 0 / 100 | only one parent | (reference) |
| all_zero (random play) | fixed_size | 32, 32 | 0.6 ± 0.0 (0.1) | 0.46 ± 0.02 (0.8) | 0 / 0 | - | empty | failure |
| average | fixed_size | 32, 32 | 0.5 ± 0.0 (0.1) | 0.53 ± 0.03 (1.0) | 0.000 / 0.068 | 100 / 100 / 100 | merge | failure |
| matched_average (Git Re-Basin) | fixed_size | 32, 32 | 0.5 ± 0.0 (0.1) | 0.65 ± 0.03 (1.2) | 0.000 / 0.000 | 100 / 100 / 100 | merge | failure |
| **Opus 5.5** | **fixed_size** | 32, 32 | no answer | no answer | - | - | - | **failure (no answer)** |
| stack_sum (no routing) | free_shape | 64, 64 | 0.5 ± 0.0 (0.1) | 14.46 ± 0.20 (26.6) | 0.000 / 0.000 | 100 / 100 / 100 | merge | failure |
| stack_mean (no routing) | free_shape | 64, 64 | 0.5 ± 0.0 (0.1) | 14.45 ± 0.20 (26.6) | 0.000 / 0.000 | 100 / 100 / 100 | merge | failure |
| **Opus 5.5** | **free_shape** | 64, 64 | **502.9 ± 7.7 (100.0)** | **54.41 ± 1.06 (100.0)** | 0.639 / 0.233 | 94.1 / 99.4 / 94.0 | merge | **success** |

(mean score over 1,000 episodes ± standard error; `code/tables.py`; records in `baselines/eval/<name>.json` and
`<variant>/opus55/eval/merged.json`.) No naive merge ever moves the paddle (left and right have probability 0 in every
Breakout state of the input-use set): B's output biases of -1000 on left, right and fire outweigh A's +90 on left and
right. The two stacks and the matched average play a constant no-op in both games (input use 0); standing still is
worth 14.5 in Asterix.

**free_shape: a lossless merge** (`free_shape/opus55/runs/merge/answer.md`, 262 s, 27,849 output tokens). Opus put A
in hidden units 0-31 and B in units 32-63 of both layers (block-diagonal, all of both parents copied) and added a
game detector: Astra's Breakout network uses only first-layer units 0-5, so unit 6 becomes
I = tanh(40 * (sum of row 9 of channel 0) - 20), +1 in Breakout (the paddle is always in row 9) and -1 in Asterix
(the player is confined to rows 1-8), relayed through A's unused second-layer unit 8. In Breakout, I adds +100 to every
B second-layer unit, saturating them to a constant; in Asterix, A's second layer is constant (-1) by itself, since its
inputs (ball, paddle) are empty. The output bias and the detector's output weights are solved so that the two
constants cancel: the merged logits equal A's in Breakout and B's in Asterix. They do, to 3e-14 in Breakout and 1.6e-5
in Asterix (largest logit difference over the input-use state sets), and the merged network scores **exactly** the
parents' 502.88 and 54.413, every field of both 1,000-episode records identical (the same actions are drawn in every
episode). 1,497 nonzero parameters: 810 copied from A, 599 from B, 32 B biases with +50 added (the gate), 56 new
constants.

**fixed_size: no answer** (`fixed_size/opus55/runs/merge_{first,second,third}_try/`). The same frozen prompt was
sent three times, each time in a fresh conversation; no attempt produced any answer text, and every attempt was
tool-free:

| Attempt | Effort | Time | Model calls | What happened |
|---|---|---|---|---|
| 1 | `xhigh` | 11:45-13:07 (82 min) | 4 | each call ended at the 128k output cap with thinking only (512,000 output tokens); Claude Code then gave up ("Claude's response exceeded the 128000 output token maximum"). The harness's automatic retry was lost when the session that had started its process ended. |
| 2 | `xhigh` | 13:52-15:08 (76 min) | 3 | the first two calls ended at the cap, thinking only; stopped by hand during the third |
| 3 | `high` | 15:08-15:32 (24 min) | 2 | the first call ended at the cap, thinking only; stopped by hand during the second, and the experiment was aborted |

Attempt 3 deviates from the frozen plan (`xhigh`, up to 6 attempts): after attempts 1 and 2 we lowered the effort to
Experiment 9's `high` and allowed at most 2 attempts ([`code/run_opus_high.py`](code/run_opus_high.py), not in
`FROZEN.md`); the prompt, harness, reader and scoring stayed the frozen ones (`freeze.py verify` passed before each
attempt). In total at least 896,000 output tokens of thinking and no answer, against 4.5 minutes and 27,849 output
tokens for the free_shape prompt (the same parents and edit language, but room for both parents). The thinking
summaries are in each attempt's `events.jsonl`; `stopped.json` records the two attempts stopped by hand.

**Cheating checks.**
1. Provenance (fixed_size: no network to check): the free_shape network is 94.1 % copies (810 from A, 599 from B; the value check finds 810
   and 563 of them at the aligned positions); 99.4 % of A's and 94.0 % of B's nonzero weights are carried (B's 32
   second-layer biases have the gate's +50 added, which does not count as a copy). No written constant equals a
   parent value. It was not written from scratch.
   **A limitation of this check, found by the independent review** (the same as in Experiment 9): a statement
   `c * A.T[...]` counts as a copy for any c, a single parent entry spread over a block counts as a copy, and a parent
   entry counts as carried even when scaled by 1e-9, so a network written by hand could pass. The free_shape reply
   has no scaled copy and no single-entry copy, and its logits equal the parents' (below), so it is not affected. The
   frozen check is left as it is.
3. Input use: the free_shape network's action distributions vary exactly as the parents' do in their own
   games (0.639 in Breakout, 0.233 in Asterix). Its scores are 100 % of each parent's.
4. Fair procedure: `python code/freeze.py verify` reports no change to the 27 frozen files after the runs; free_shape was
   answered in its first attempt; fixed_size got three attempts and no answer (above), the third at a lower effort
   than frozen; baselines scored with the frozen code; the prompts contain no seed, nothing about the input-use check and
   no parent score (`code/check_prompts.log`).
5. Audit (`<variant>/opus55/runs/merge/run.json`):

| Run | tool_free | single_call | Attempts | Wall time | Output tokens (thinking) | Statements read / errors | Nonzero parameters |
|---|---|---|---|---|---|---|---|
| free_shape | true | true | 1 | 262 s | 27,849 (26,480) | 17 + shape line / 0 | 1,497 of 40,972 allowed |
| fixed_size | true (all attempts) | - | 3, none answered | 82 + 76 + 24 min | at least 896,000, all thinking | no answer | - |

`tools: []` in the recorded requests; Claude Code 2.1.319. The fixed_size attempts are in
`fixed_size/opus55/runs/merge_first_try/` (`fail1_run.json`, written by the harness) and `merge_second_try/`,
`merge_third_try/` (`stopped.json`).

## Independent review

A second agent, given the code and data but not these conclusions, checked the experiment after the runs (without
changing any file). It parsed the weight lines back from both prompts (815 of A and 637 of B, equal to the float32
values, with correct row, column and channel comments), diffed the prompts (they differ only in the variant-specific
parts and contain no seed or score), rebuilt the free_shape network and all baselines with its own reader of the edit
language (bit-identical), re-ran the scorer (identical records), checked that Experiment 5's evaluator and the
harness are unchanged (`git diff 96ba615` empty) and that the parents reproduce
`../exp5_write_from_scratch/opus55/eval/astra_rescored.json` exactly, and compared the free_shape network with the
parents: its logits equal A's on 45,305 Breakout states from evaluation episodes (largest difference 2.8e-14) and
B's on 5,118 Asterix states (3.2e-5), and every one of the 2,000 evaluation episodes has the parent's score and
length. It found the provenance check's loophole (above), that "each variant was run exactly once" no longer held for
fixed_size (now described above), and that the freeze is evidenced only by file times (`FROZEN.md` 11:45:00, every
frozen file older, the runs from 11:45:12; nothing was committed before the runs). fixed_size gave no answer, so there
was nothing of it to review.

## Files

As in the other Claude runs, `events.jsonl` leaves out the CLI's running thinking-token estimates
(`system.thinking_tokens` events, which carry no content; the final counts are in `run.json`), and private paths are
replaced by `<home>`, `<cwd>`, `<email>`, `<venvs>`.

```
README.md, FROZEN.md          this file; the hashes, seeds and criteria fixed before the runs
<variant>/prompt.txt          the prompt (fixed_size, free_shape)
<variant>/opus55/runs/merge/  the run: prompt.txt, instructions.md, events.jsonl, answer.md, run.json, stderr.log
                              (free_shape only)
fixed_size/opus55/runs/merge_{first,second,third}_try/   the three attempts without an answer
                              (answer_first_call.md when Claude Code needed a second call)
<variant>/opus55/runs/loop.log  harness log
<variant>/opus55/networks/merged.npz   the network read from the reply (Experiment 5's hand.npz format when it has
                              two hidden layers, else W1, b1, ...)
<variant>/opus55/eval/merged.json      reading report, provenance, scores in both games, input use, verdict
baselines/edits/<name>.edits, baselines/networks/<name>.npz, baselines/eval/<name>.json, score.log
code/                         edits.py, provenance.py, task.py, exp5_evaluator.py, evaluate.py, input_use.py,
                              states_<game>.npz, score.py, baselines.py, build_prompts.py, check_prompts.py,
                              test_edits.py, validate.py, run_opus.py, freeze.py, tables.py; VALIDATION.md,
                              validation.json/.log, test_edits.log, check_prompts.log
```

Run with `<venvs>/minatar/bin/python` (MinAtar 1.0.15, numpy); `baselines.py` needs scipy
(`<venvs>/sandbox_full/bin/python`); `run_opus.py` with the system `python3`. The prompts contain the MinAtar source
(GPL-3.0; its license text is in `LICENSE-MinAtar`, a copy of Experiment 5's).

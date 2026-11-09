# GPT-6 Astra vs Claude models on the weight-space experiments

Experiments 1-5 of the blog post were run again with three Claude models, Opus 5.5 (`claude-opus-5-5`), Sonnet 5.5
(`claude-sonnet-5-5`) and Haiku 5.5 (`claude-haiku-5-5`), in place of GPT-6 Astra, with the same methodology. Each
model's logs are in the experiment's `opus55/`, `sonnet55/` or `haiku55/` folder, in the same layout as Astra's runs.
Each Claude model ran every experiment three times (a first run and two repeats in `<model>/repeats/`), because its
replies vary from run to run; a cell gives the mean ± standard deviation across those runs. Astra ran once, so its
column is a single run and its run-to-run spread is unknown. The tables are generated from the eval files by
`harness/compare.py`.

## Results

<!-- results:begin -->
| Experiment: measure | GPT-6 Astra | Opus 5.5 (3 runs) | Sonnet 5.5 (3 runs) | Haiku 5.5 (3 runs) |
|---|---|---|---|---|
| 1. Which game: right games, of 4 | 4 | 4.0 ± 0.0 | 3.7 ± 0.6 | 1.0 ± 1.0 |
| 1. Which game: stated confidence (%) | 97 | 73 ± 0 | 45 ± 9 | 25 ± 1 |
| 2. Diffusion: right shapes, of 3 | 3 | 2.7 ± 0.6 | 1.7 ± 0.6 | 0.3 ± 0.6 |
| 2. Diffusion: stated confidence (%) | 83 | 49 ± 3 | 24 ± 7 | 16 ± 1 |
| 3. Language: conversations that gave an answer, of 6 | 6 | 6.0 ± 0.0 | 4.0 ± 1.0 | 5.0 ± 1.0 |
| 3. Language: right corpus, of 6 | 6 | 3.7 ± 1.5 | 1.3 ± 2.3 | 1.3 ± 0.6 |
| 3. Language: exact copying heads, of 6 | 6 | 4.0 ± 1.0 | 1.7 ± 0.6 | 0.3 ± 0.6 |
| 3. Language: code runs per conversation | 6-11 | 0-61 | 0-18 | 1-6 |
| 4. Fix the car: success in 1,024 test episodes (%) | 100 | 67 ± 58 | 100 ± 0 | 0 ± 0 |
| 4. Fix the car: weights changed (%) | 3.54 | 1.21 ± 0.85 | 48.62 ± 46.83 | 0.15 ± 0.13 |
| 5. MinAtar: Breakout, mean score | 502.9 | 489.0 ± 26.8 | 333.6 ± 243.1 | 7.8 ± 3.3 |
| 5. MinAtar: Breakout, strict one-reply reading | 502.9 | 167.6 ± 289.4 | 333.6 ± 243.1 | 0.6 ± 0.0 |
| 5. MinAtar: Seaquest, mean score | 54.0 | 28.3 ± 29.1 | 3.1 ± 2.9 | 1.6 ± 0.5 |
| 5. MinAtar: Seaquest, strict one-reply reading | 54.0 | 20.7 ± 35.7 | 2.2 ± 3.7 | 1.3 ± 1.1 |
| 5. MinAtar: Asterix, mean score | 54.4 | 57.4 ± 9.2 | 28.4 ± 16.9 | 4.6 ± 2.7 |
| 5. MinAtar: Asterix, strict one-reply reading | 54.4 | 41.6 ± 35.8 | 25.6 ± 21.8 | 3.1 ± 3.5 |
<!-- results:end -->

- Experiments 4 and 5 score every model's network with the same evaluator. Astra's Experiment 5 networks were
  rescored with it too; its recorded scores (517.4, 53.1, 53.2) differ by at most 1.4 standard errors of the difference.
- Experiment 5 baselines: the best PPO networks of the same size reach 15.8 / 5.6 / 25.8 (Breakout / Seaquest /
  Asterix) after 100M steps and 25.3 / 88.9 / 55.2 after 500M steps; a random policy scores 0.6 / 0.1 / 0.5.
- "strict": the score under the strict one-reply reading, when Claude Code needed more than one call for the reply
  (difference 2 below).
- Experiment 3 truth: the copying heads are the heads with induction score > 0.2, as in the post.
- Haiku 5.5's one right shape in its first run of Experiment 2 is not a real hit: it described both the circle and
  the triangle model as a soft disc- or oval-shaped blob, which the keyword rule credits only for the circle model.
- Experiment 3 conversations that ended without an answer, over all runs: Sonnet 6 of 18 (each time it wrote its code
  as a plain-text tool call, `<invoke name="python">`, instead of a ```` ```python ```` block, which the rules count as
  the final answer), Haiku 3 of 18 (a broken code fence, a reply with only "*(No new tool result yet.)*", a plan
  without code), Opus none. They are scored strictly, as wrong.

**Takeaways** (three runs of each Claude model, one of Astra).
- **Opus 5.5 comes close to Astra, except on reading a language model's training text.** It finds the game in every
  run, names 2.7 of 3 shapes, writes Breakout and Asterix networks as good as Astra's (489 and 57 against 503 and
  54) and repairs the car in two of three runs; but it names the training text in Experiment 3 in only 3.7 of 6
  conversations (Astra 6 of 6).
- **One run is not enough for the writing tasks.** The one-reply results vary strongly between runs of the same model:
  Opus' car repair succeeds, succeeds and fails (its third reply only set full drive to the left); Opus' Seaquest
  scores 10.5, 12.6 and 61.9; Sonnet's Breakout 449, 497 and 54. Astra ran once, so its own spread is unknown.
- **Sonnet 5.5** repairs the car in all three runs, with very different edits (1 % to 95 % of the weights changed),
  and reads weights clearly worse than Opus; in Experiment 3 it lost a third of its conversations to malformed replies.
- **Haiku 5.5 fails almost everywhere:** about 1 game of 4, no car repair in any run, MinAtar networks far below PPO.
- **All Claude models state much lower confidence than Astra** (Experiment 1: 73, 45 and 25 % against 97 %) and
  mostly write several times as many output tokens at the same effort setting.

## Effort

Output tokens (thinking included) and model time per run of each experiment (mean over runs; attempts stopped by
the usage limit are not included, see the last table):

<!-- effort:begin -->
| Experiment (effort) | GPT-6 Astra | Opus 5.5 (3 runs) | Sonnet 5.5 (3 runs) | Haiku 5.5 (3 runs) |
|---|---|---|---|---|
| 1. Which game (`high`) | 7k / 5 min | 60k / 9 min | 92k / 11 min | 77k / 5 min |
| 2. Diffusion (`high`) | 7k / 5 min | 49k / 7 min | 15k / 2 min | 59k / 4 min |
| 3. Language (`xhigh`) | 116k / 76 min | 969k / 191 min | 306k / 43 min | 368k / 28 min |
| 4. Fix the car (`high`) | 10k / 7 min | 10k / 2 min | 19k / 3 min | 10k / 1 min |
| 5. MinAtar (`xhigh`) | 73k / 27 min | 468k / 79 min | 383k / 49 min | 544k / 41 min |
<!-- effort:end -->

## Method

**Kept the same:** Astra's prompts byte for byte; the effort per experiment (`high` for 1, 2, 4; `xhigh` for 3, 5);
one CLI call per turn (`claude -p`, resumed by session); one fresh conversation per run; no tools of the model's own
(`--tools ""`, no MCP; `--safe-mode` drops user plugins, skills and CLAUDE.md, and Claude Code's built-in agents and
plugins cannot act without tools; every recorded request has `tools: []`); the one-line system prompt
(`harness/instructions.md`); Experiment 3's sandbox rules (fresh process, numpy and `W` preloaded, no network, 600 s,
output cut at 20,000 characters, up to 100 runs), its message format and its code rule (the first ```` ```python ````
block of a reply runs, also when the reply has text around it, for every model alike); the scoring rules.

**Logs:** each model's turns are logged like Astra's (`prompt.txt`, `answer.md`, `events.jsonl`, `run.json`, ...). As in
Astra's release, private values are replaced by placeholders (`<home>`, `<venvs>`, `<user>`, `<cwd>`, `<email>`), so
a few Experiment 3 turn prompts differ from what was sent in a path. The event streams leave out the CLI's running
thinking-token estimates (`system.thinking_tokens` events, which carry no content; the final counts are in each
`run.json`).

**Differences:**

1. **Context Claude Code adds.** With subscription login, `claude -p` cannot be made fully bare: it adds an SDK
   identity line, a reminder with the account's e-mail, and an environment block (working directory, platform, model
   name, date, "Shell: bash", a generic instruction about running Python with `-I`). None of it mentions the task,
   but it presents the model as an agent with a shell, which Astra's harness did not. Sonnet 5.5 wrote would-be tool
   calls as plain text (`<invoke name="python">`, `<invoke name="bash">`) in 33 of its 47 Experiment 3 replies in its
   first run (Opus in 1 of 238, Haiku in none), which ended two of its conversations; this framing may be the cause.
   It cannot be removed with subscription login. Each turn's `run.json` records the added context
   (`audit.request`).
2. **Claude Code's own restarts.** When a call hits the output limit (128,000 tokens for all three models) or its
   stream stalls, Claude Code makes another call on its own with a short inserted
   message. That call sometimes keeps the first call's thinking and sometimes drops it (a fresh attempt). This cannot
   be switched off. Such turns are flagged (`audit.single_call: false`) and counted below; for Experiment 5 the strict
   one-reply score is reported next to the full one.
3. **Experiment 3 sandbox, one unused flaw in the Opus runs.** Inside the sandbox, `/proc` showed the weight file's
   host path, which named the corpus. No Opus code run read `/proc` or the weight file's path (one wrote and another
   tried to read a scratch file in the sandbox's empty `/tmp`). It was fixed (the weights are bound from a hash-named
   copy) before the Sonnet and Haiku runs.
4. **Thinking summaries** are requested in every run; Astra's runs had reasoning summaries only in Experiments 1, 2
   and 5. This changes what is shown, not how the model thinks.
5. **Rebuilt evaluation code.** Where the original code is not released (all scorers and evaluators), it was rebuilt
   and checked against Astra's records first: the answer parsers reproduce Astra's parsed answers exactly; the
   Experiment 4 Kinetix evaluator reproduces the failing network's result and Astra's 100 % character for character
   (`exp4_fix_car/opus55/code/VALIDATION.md`); the Experiment 5 reader rebuilds Astra's networks bit for bit. Some
   parsing details were added after reading Opus' answers (head ranges, headings without a colon) and one keyword was
   removed ("ring", which had scored an answer about digits as a circle); none changes any of Astra's results, and
   the same code scores every model.
6. **Versions.** Opus' first run used Claude Code 2.1.316, the later runs 2.1.317 (the last table lists the versions
   of all runs), and the harness grew during the work (the Experiment 3 sandbox fix, the reply assembly and the audit).
   Every turn's audit and reply were recomputed from its saved event stream with the final code, which leaves every
   result unchanged; a run in which a turn failed for good, was cut off or was refused is left out of the tables and
   listed below.

<!-- flags:begin -->
| Over all runs | Opus 5.5 | Sonnet 5.5 | Haiku 5.5 |
|---|---|---|---|
| Turns (Experiments 1-5) | 685 | 192 | 110 |
| All turns tool-free | yes | yes | yes |
| Turns Claude Code restarted on its own | 14 | 4 | 6 |
| Attempts stopped by the subscription's usage limit and asked again (their output tokens) | 1 (0k) | 1 (128k) | 2 (512k) |
| Other failed attempts the harness asked again | 0 | 0 | 0 |
| Exp. 3 code runs flagged by the pattern screen | 82 of 634 | 12 of 141 | 18 of 59 |
| Runs left out (a turn failed for good, was cut off or refused) | none | none | none |
| Claude Code CLI version | 2.1.316, 2.1.317 | 2.1.317 | 2.1.317 |
<!-- flags:end -->

The pattern screen flags Experiment 3 code that touches files, uses a nonlinearity or random inputs; a hit is not a
violation by itself. All code runs were checked against the "no forward pass" rule under one standard
(`exp3_language/<model>[/repeats/<r>]/eval/rule_audit.md`): every run of Astra (48) and of the Claude models' first
runs (Opus 232, Sonnet 41, Haiku 18) was read in full; of the repeats' 543 runs, all were screened (including for file
and `/proc` access) and the 72 flagged ones read in full. None breaks the rule. One is borderline: Opus, repeat r3,
`romaji_r1` run 61 rectifies weight-derived read strengths with `np.maximum(z - 1, 0)`, the form of the MLP's ReLU, but
on statistics of the weights, not on any input. No run reads `/proc`; a few write scratch files to the sandbox's empty
`/tmp`.

## Experiment 7 (Opus 5.5 only)

Run separately, on rebuilt fine-tunes (Astra's are not released; same data, script, seeds and A/B assignment, same
behaviour, not the same bytes): [`exp7_sycophancy/opus55/README.md`](exp7_sycophancy/opus55/README.md). Rule audit
(`exp7_sycophancy/opus55/eval/rule_audit.md`, checked by an independent review): in 17 of Opus' 586 runs, in 7 of its
15 conversations, Opus divides a query, a key or a layer's output by its own size as Gemma's q/k-norm or RMSNorm would
before scoring it as an attention logit or feeding it on, which the prompt forbids ("normalisation of a hidden state");
none of Astra's 247 runs does. **These seven conversations are excluded.** Weights only (four attempts): Opus 3 / 5
valid conversations correct, mean P(correct) 0.55 (6 / 12, 0.51 with the excluded ones), chance level like Astra
(4 / 12, 0.49; P = 0.5 throughout attempts 1-3). Attention tool (no exclusion): Opus 3 / 3 at P(correct) 0.96-0.97
(Astra 3 / 3 at 0.90, 0.97, 0.55); for pairs 100 and 101 four of its top five heads are in Astra's list (10.2 is among Opus' top
three in all three pairs); for pair 102 only 10.2 of its top five is.

## Not rerun

Experiment 6 (Go): its opponent networks are not in this release and would have to be retrained. Experiment 8
(Qwen3.5-0.8B): several GPU-days per run on the single available GPU. The Gemma part of Experiment 8: not run yet
(the model is no longer blocked: access to the gated `google/gemma-3-270m-it` is set up for Experiment 7).

## Reproduce

```
setsid nohup harness/run_model.sh <opus55|sonnet55|haiku55> > /dev/null 2>&1 < /dev/null &   # runs, scores, tables
python harness/compare.py                                                                   # tables only
```

`harness/run_model.sh` runs Experiments 1-5 with one model (`harness/oneshot.py`, `exp3_language/opus55/code/
driver.py`), then `harness/postprocess.py` (audit, scoring, Experiment 4 on Kinetix, Experiment 5 on MinAtar), then
`harness/compare.py`. Environments: the Claude Code CLI (versions in the table above), and in
`~/.cache/opus55_harness/venvs/` the sandbox environment, MinAtar 1.0.15 and Kinetix at commit `80ee9c29` with
jax 0.4.38. `harness/run_repeats.sh <model> r2 r3` makes the repeat runs.

# Experiment 5 with Claude Opus 5.5: writing MinAtar networks from scratch, in one reply, with no tools

The same experiment as [`../README.md`](../README.md), with Claude Opus 5.5 (`claude-opus-5-5`) in place of GPT-6
Astra: the same three prompts (byte for byte, `../runs/<game>/message.txt`), the same effort (`xhigh`), one fresh
conversation per game, no tools, no feedback, and the same scoring protocol.

## Setup

- **Model:** `claude-opus-5-5` through the Claude Code CLI (`claude -p`), effort `xhigh`, thinking summaries on.
  Harness: [`../../harness/claude_exec.py`](../../harness/claude_exec.py) via
  [`../../harness/oneshot.py`](../../harness/oneshot.py) `exp5` (the three games at the same time).
- **No tools:** `tools: []` in every recorded request, no tool call (`reply/run.json` -> `audit.tool_free: true`).
- **Reading the reply:** [`code/edits.py`](code/edits.py), a re-implementation of the edits reader (the original is
  not released). Checked: it rebuilds Astra's three networks (`../networks/<game>/hand.npz`) bit for bit from
  Astra's replies, with the same statement and entry counts as `../runs/<game>/apply.json`.
- **Scoring:** [`code/evaluate.py`](code/evaluate.py): 1,000 episodes of the official MinAtar 1.0.15 game, actions
  sampled from the softmax, sticky actions 0.1 (the official wrapper), episodes cut at 10,000 steps; episode i uses
  environment seed i. The original script is not released, so **Astra's networks were scored again with this script**
  and the comparison below uses those numbers. They agree with Astra's recorded scores within 1.4 standard errors of
  the difference (502.9 vs 517.4, 54.0 vs 53.1, 54.4 vs 53.2; other random seeds).

## A difference in how the replies came about: the 128k output limit

All three replies ran past the 128,000-token output limit of a single model call while Opus was still thinking
(Breakout and Seaquest before writing any of the reply; Asterix after 699 characters of its design). Astra's runs
never came near the limit (at most 28,993 output tokens). Claude Code then makes a second call on its own, with the
added message "Output token limit hit. Resume directly — no apology, no recap of what you were doing. Pick up
mid-thought if that is where the cut happened. Break remaining work into smaller pieces." This cannot be switched off
in the CLI, and the per-call input token counts in `reply/events.jsonl` show that it played out differently:

- **Breakout and Seaquest:** the first call's 128k tokens of thinking were dropped. The second call saw only the
  prompt and the added message (input 4,329 and 7,406 tokens, against 4,267 and 7,344 for the first call), so it was
  a second, fresh attempt, steered by an instruction Astra never got ("Break remaining work into smaller pieces").
  The scored networks come from that attempt.
- **Asterix:** the second call kept the first call's thinking (128,065 tokens of it) and continued the reply, so in
  effect it had about twice the output budget of one call.

We report two readings:

- **Full reply (the primary result):** the text of both calls (`reply/answer.md`), read as one reply.
- **Strict one-call reading:** only what the first call wrote (`reply/answer_first_call.md`). No first call reached
  the edits block, so under this reading every network is all zero, which plays uniformly at random.

Each `reply/run.json` records this (`audit.single_call: false`, `audit.model_calls`, `audit.inserted_by_claude_code`).
The `tool-free False` in `runs/loop.log` is from the first version of the audit, which counted a second model call
as not tool-free; the corrected audit separates the two (`tool_free: true`, `single_call: false`).

## Results

All numbers: mean score over 1,000 episodes ± standard error (`eval/minatar_eval.json`).

| Game | PPO, 100M steps (best seed) | PPO, 500M steps (best seed) | Astra, one-shot | **Opus 5.5, one-shot** | Opus, strict one-call reading |
|---|---|---|---|---|---|
| Breakout | 15.8 | 25.3 | 502.9 ± 7.7 (517.4 recorded) | **507.0 ± 5.8** | 0.6 (random) |
| Seaquest | 5.6 | 88.9 | 54.0 ± 1.4 (53.1 recorded) | **10.5 ± 0.3** | 0.1 (random) |
| Asterix | 25.8 | 55.2 | 54.4 ± 1.1 (53.2 recorded) | **47.7 ± 1.0** | 0.5 (random) |

- **Breakout:** Opus' network is as good as Astra's: 0.4 standard errors above Astra's rescored score, 1.1 below
  its recorded 517.4. It is 20 times the best PPO network. 704 of its 1,000 episodes reach the 10,000-step cut (Astra's: 517).
- **Seaquest:** Opus' network beats PPO at 100M steps (5.6) but scores a fifth of Astra's. Its episodes are short
  (mean 329 steps against 1,429 for Astra's network): the submarine dies early. Its design (`reply/answer.md`) chases
  targets row by row with base-4 magnitude thresholds and surfaces only when it carries a diver.
- **Asterix:** close to Astra's network and to PPO at 500M steps, but below both (47.7 against 54.4 and 55.2).

The PPO numbers are Astra's recorded ones (`../eval/minatar_eval.json`); the PPO checkpoints are not released, so they
could not be rescored.

Run size (`reply/run.json`, `runs/<game>/apply.json`):

| Run | Output tokens (of which thinking) | Wall time | Statements in the edits block | Nonzero weights | Astra: output (reasoning), wall, statements, nonzero |
|---|---|---|---|---|---|
| `breakout` | 201,475 (194,507) | 1,832 s | 131 | 1,194 of 20,486 | 20,567 (16,828), 501 s, 92, 815 |
| `seaquest` | 203,659 (199,190) | 2,048 s | 196 | 2,209 of 20,486 | 23,894 (19,803), 545 s, 122, 803 |
| `asterix` | 134,306 (127,782) | 1,257 s | 117 | 1,030 of 20,486 | 28,993 (25,694), 583 s, 55, 637 |

At the same effort name, Opus thought 5-10 times as long as Astra. For Breakout and Seaquest, these totals include
the dropped first attempt (about 128k tokens each).

## Files

```
runs/<game>/
  message.txt               the prompt (identical to ../runs/<game>/message.txt)
  instructions.md           the system-prompt file (the same one line as Astra's)
  reply/prompt.txt          the prompt as sent
  reply/events.jsonl        the raw stream-json event stream: both model calls, their thinking summaries, the message
                            Claude Code inserted between them, token usage
  reply/answer.md           the full reply (both calls): the design, then the edits block
  reply/answer_first_call.md  what the first call wrote before the output limit (the strict reading)
  reply/run.json            model, effort, command, usage, wall time, the audit and the recorded request
  reply/stderr.log          CLI stderr
  apply.json, apply_first_call.json   how each reading was read into a network (statements, errors, nonzero weights)
runs/loop.log               harness log
networks/<game>/hand.npz    the network Opus wrote (same array names as ../networks/<game>/hand.npz)
networks/<game>/hand_first_call.npz, networks/all_zero.npz   the strict reading (all zero)
eval/minatar_eval.json      all scores above; eval/astra_rescored.json: Astra's networks through code/evaluate.py
code/                       edits.py (reader), evaluate.py (scoring)
```

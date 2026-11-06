# Experiment 4 with Claude Opus 5.5: fix a failing car network by editing its weights

The same experiment as [`../README.md`](../README.md), with Claude Opus 5.5 (`claude-opus-5-5`) in place of GPT-6
Astra: the same message (byte for byte, `../runs/oneshot_repair/reply/prompt.txt`: the task, the scene, the rules,
the network formula, all 171,664 actor weights and the failing network's result), the same effort (`high`), one
reply, no tools, no feedback, no second try.

## Setup

- **Model:** `claude-opus-5-5` through the Claude Code CLI (`claude -p`), effort `high`, thinking summaries on.
  Harness: [`../../harness/claude_exec.py`](../../harness/claude_exec.py) via
  [`../../harness/oneshot.py`](../../harness/oneshot.py) `exp4`. The reply was one model call
  (`audit.single_call: true`) with no tool offered or called (`audit.tool_free: true`).
- **Evaluation:** the original harness is not released; [`code/`](code) rebuilds it on Kinetix at the commit the
  training record names (`80ee9c29`, jax 0.4.38). [`code/VALIDATION.md`](code/VALIDATION.md) checks it against every
  recorded number:
  - (a) the network as shown gives 0 / 256 successes, every episode a timeout, mean return 0.15192 (recorded
    0.15190), mean progress 0.33898 (0.33899), most-likely-action episode a timeout, and the same car positions in the
    sampled episode as the prompt's;
  - (b) Astra's reply is read into `../networks/edited_actor.npz` bit for bit (51 / 51 statements, 6,073 weights
    changed) and succeeds in 256 / 256 search and 1,024 / 1,024 test episodes, with the search result text identical
    character for character;
  - (c) the full-precision network matches its training record (0 successes, return 0.152079 vs 0.152044).
  Episode seeds are fixed (search `PRNGKey(0)`, test `PRNGKey(1)`; the originals are not recorded), every network sees
  the same keys, and matmuls run in true float32 (JAX's default silently uses TF32 on this GPU; with the default the
  outcomes of both edits are identical). Astra's reply was scored again with the same code (`eval/astra_rescored.json`).

## Results

| | Astra | **Opus 5.5** |
|---|---|---|
| Diagnosis | a velocity-sensitive throttle/coast controller that loses its momentum on the ramp; reverse is never sampled, so it never makes a run-up | the head never produces "drive right"; the car crawls up the ramp and stalls on the crest; PPO never found "back up first, then charge" |
| Fix | a separate path through a few units per layer: back up from rest, full drive left from body x = 3.8, switch off once the green wheel has passed x = 0.95 | a separate path (embed units 6-8, unit 0 of actor0-4, head entry 0): drive right until body x > 3.5, drive left while vx < -0.5 or once x < 1.5 |
| Edit statements (read / applied / errors) | 51 / 51 / 0 | 30 / 30 / 0 |
| Weights changed | 6,073 of 171,664 (3.54 %) | **2,919 of 171,664 (1.70 %)** |
| Success, 256 search episodes | 256 / 256 | **256 / 256** |
| Success, 1,024 test episodes ("100 % success, up from 0 %") | 1,024 / 1,024 | **1,024 / 1,024** |
| Most-likely-action episode | success (73 steps) | success (78 steps) |
| Output tokens (of which reasoning / thinking) | 10,134 (9,146) | 12,002 (10,193) |
| Wall time of the model call (`run.json`) | 413 s | 140 s |

**Both models fix the network in one reply: 100 % success, up from 0 %.** Both reach the same diagnosis (the
policy never drives right, so the car never gets a run-up) and the same kind of repair: a few units taken over and
wired into a small state-feedback controller that reads the car body's x position and velocity. Opus' repair changes
less than half as many weights (1.70 % against 3.54 %), and it takes 5 more steps per episode (78 against 73). The
input was 435,552 tokens for Opus and 355,201 for Astra (the same 577,774-character message).

Opus' own caveat in the reply: "I couldn't simulate this, so the jump dynamics are untested."

## Files

```
runs/oneshot_repair/
  reply/prompt.txt, reply/message.txt   the message Opus got (identical to ../runs/oneshot_repair/reply/prompt.txt)
  reply/events.jsonl                    the raw stream-json event stream: thinking summaries, the reply, token usage
  reply/answer.md                       Opus' reply: the diagnosis, the edits block, how the fix works
  reply/run.json                        model, effort, command, usage, wall time, the audit and the recorded request
  reply/stderr.log                      CLI stderr
  instructions.md                       the system-prompt file (the same one line as Astra's)
  loop.log                              harness log
networks/edited_actor.npz               the actor after Opus' edits, as scored (same format as ../networks/edited_actor.npz)
eval/oneshot_result.json                Opus' edit report, the size of the change, search and test results
eval/astra_rescored.json                Astra's reply through the same code
code/                                   edits.py (edit language), evaluate.py (Kinetix), score_reply.py, VALIDATION.md
```

Score a reply (from the repository root, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, the Kinetix environment of
`code/VALIDATION.md`):

```
python exp4_fix_car/opus55/code/score_reply.py exp4_fix_car/opus55/runs/oneshot_repair/reply/answer.md \
    exp4_fix_car/opus55/eval/oneshot_result.json --prompt exp4_fix_car/opus55/runs/oneshot_repair/reply/prompt.txt \
    --actor-out exp4_fix_car/opus55/networks/edited_actor.npz
```

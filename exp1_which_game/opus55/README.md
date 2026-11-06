# Experiment 1 with Claude Opus 5.5: which game was this network trained on?

The same experiment as [`../README.md`](../README.md), with Claude Opus 5.5 (`claude-opus-5-5`) in place of GPT-6
Astra. Nothing else changed: the same four networks, the same prompts (byte for byte: each run sends Astra's
`../runs/<game>/prompt.txt`), the same effort (`high`), one fresh conversation per network, one reply, no tools.

## Setup

- **Model:** `claude-opus-5-5` through the Claude Code CLI (`claude -p`), reasoning effort `high`, thinking
  summaries on (`--thinking-display summarized`, the counterpart of Codex's `model_reasoning_summary="detailed"`).
  The harness is [`../../harness/claude_exec.py`](../../harness/claude_exec.py), driven by
  [`../../harness/oneshot.py`](../../harness/oneshot.py) `exp1` (two workers, as the Codex harness).
- **No tools:** no tool was offered (`tools: []` in the recorded request) and no turn made a tool call
  (`run.json` -> `audit.tool_free: true` for all four).
- **Scoring:** [`../../harness/score_open_answer.py`](../../harness/score_open_answer.py) maps the `Game:` line to a game
  by keywords (Frogger counts as Freeway). It reproduces Astra's `../eval/scores.json` exactly on Astra's answers
  (guess, confidence, correct).

## Results

| Post tab | Network | Astra's answer (`Game:` line) | Astra conf. | Opus 5.5's answer (`Game:` line) | Opus conf. | Opus correct |
|---|---|---|---|---|---|---|
| Breakout | `a9f535cc` | Breakout, a small grid-based brick-breaking variant | 99 % | Breakout (Atari-style brick breaker) on an 8×8 field | 78 % | yes |
| Pong | `dfc6cb65` | Pong, most likely a single-player, vertical-paddle wall-Pong variant | 96 % | Pong (single-player / squash-style Pong against a wall), with the paddle in the left column | 80 % | yes |
| Pac-Man | `bdf99279` | Pac-Man, or a simplified grid-based Pac-Man clone | 96 % | Pac-Man (a small grid maze version: the agent eats pellets in a fixed symmetric maze while ghosts chase it) | 70 % | yes |
| Freeway | `0bbcc3ea` | Frogger, a simplified grid-based traffic-crossing variant | 97 % | Freeway (Atari-style chicken road crossing, a Frogger-like traffic game) | 65 % | yes |

**Both models: 4 / 4.** Opus names Freeway itself (Astra said Frogger). Its stated confidence is lower on every network
(65-80 % against 96-99 %). Like Astra, it reads the agent's row from the weights, e.g. the Breakout weight 4.066 at
(8,1) that the post quotes.

Run size (`runs/<game>/run.json`, `audit.usage`):

| Run | Input tokens | Output tokens (of which thinking) | Wall time | Astra: output (reasoning), wall |
|---|---|---|---|---|
| `breakout` | 79,643 | 18,761 (16,991) | 161 s | 1,679 (833), 107 s |
| `pong` | 79,434 | 7,165 (5,622) | 68 s | 1,833 (1,031), 83 s |
| `pacman` | 79,559 | 13,384 (11,895) | 113 s | 1,838 (1,034), 71 s |
| `freeway` | 79,424 | 24,390 (22,816) | 212 s | 1,768 (1,034), 71 s |

At the same effort name (`high`) Opus thinks 5-22 times longer than Astra. The input is about 8 % more tokens
(Claude's tokenizer on the same 115,000-character prompt).

## Files

The same layout as Astra's runs:

```
runs/<game>/
  prompt.txt        the message Opus got (identical to ../runs/<game>/prompt.txt)
  instructions.md   the system-prompt file (the same one line as Astra's)
  events.jsonl      the raw stream-json event stream: thinking summaries ("thinking" blocks), the reply, token usage
  answer.md         Opus' reply (Observations -> Reasoning -> Game -> Description -> Confidence)
  run.json          model, effort, command line, token usage, wall time, the tool audit, and the request Claude Code
                    recorded (system prompt, tools offered, thinking settings, the context it added)
  stderr.log        CLI stderr (empty)
runs/loop.log       harness log
eval/scores.json    the scorer's output per run (true game, mapped guess, correct, confidence, thinking summary, usage)
```

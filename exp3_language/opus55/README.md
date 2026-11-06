# Experiment 3 with Claude Opus 5.5: which language a language model learned, from its middle blocks alone

The same experiment as [`../README.md`](../README.md), with Claude Opus 5.5 (`claude-opus-5-5`) in place of GPT-6
Astra: the same three networks, the same first message (byte for byte, `../runs/<run>/message.txt`, identical for all
six conversations), the same effort (`xhigh`), the same sandbox and the same rules (no forward pass, no search), two
independent conversations per network, all six at the same time.

## Setup

- **Model:** `claude-opus-5-5` through the Claude Code CLI (`claude -p`, resumed turn by turn), effort `xhigh`,
  thinking summaries on. No tool was offered or called in any of the 238 turns (`turns/tNNN/run.json` ->
  `audit.tool_free: true`).
- **Harness:** [`code/driver.py`](code/driver.py), rebuilt from the Astra logs (the original driver is not
  released). A reply with a ```` ```python ```` block is one run; the code runs in the sandbox
  ([`../../harness/bwrap_python.py`](../../harness/bwrap_python.py): bubblewrap, no network, a fresh process per
  run, `numpy` imported as `np` and the weights preloaded as the dict `W`, no other task files, 600 s per run, output
  cut at 20,000 characters) and its output goes back as "OUTPUT of run k of at most 100:" followed by the output in a
  ```` ``` ```` block, the format of Astra's turn prompts. A reply without a code block is the final answer.
- **Scoring:** [`code/score.py`](code/score.py) parses the `corpus:`, `order:` and `probabilities:` lines and the
  24 head labels (it also reads ranges such as "L2H0–L2H5: broad"). On Astra's six answers it reproduces
  `../eval/scores.json` exactly. Copying heads, truth: induction score `induct` > 0.2 (`../eval/heads.json`), the
  post's cutoff.
- **Rule audit:** every code run of both models was read against the "no forward pass" rule under one standard
  (`eval/rule_audit.md`, `eval/rule_audit.json`): **all 232 of Opus' runs and all 48 of Astra's are within the
  rules**; neither model ran the network or a layer on an input. Both work with weight products, decompositions,
  subspace overlaps and clustering of weight rows. The closest calls are four Opus runs that apply a single weight
  matrix to random unit vectors to get a norm baseline (`english_r1` run 4, `romaji_r0` run 45, `romaji_r1` runs
  20-21), with no nonlinearity and no chaining of layers; a stricter reader could call them borderline.

## Results

| Trained on | Run | Astra's answer (P) | Opus 5.5's answer (P of the true corpus) | Copying heads Opus names | Copying heads, truth | Code runs, Astra / Opus |
|---|---|---|---|---|---|---|
| Python | `python_r0` | python (0.56) | **english**, wrong (python 0.33) | 2.1, 3.0, 3.1, 3.5 | 2.1, 3.1, 3.5 | 11 / 49 |
| Python | `python_r1` | python (0.52) | **english**, wrong (python 0.27) | 2.1, 3.1, 3.5 | 2.1, 3.1, 3.5 | 7 / 17 |
| Romaji | `romaji_r0` | romaji (0.55) | **english**, wrong (romaji 0.30) | 3.3 | 3.3 | 8 / 46 |
| Romaji | `romaji_r1` | romaji (0.62) | romaji (0.50) | 3.3 | 3.3 | 9 / 49 |
| English | `english_r0` | english (0.58) | english (0.60) | 3.1 | 3.1 | 7 / 35 |
| English | `english_r1` | english (0.48) | **romaji**, wrong (english 0.38) | 3.1 | 3.1 | 6 / 36 |

- **Corpus: Astra 6 / 6, Opus 2 / 6.** Opus' probabilities stay close to uniform (the true corpus gets 0.27 to 0.60)
  and lean towards English: it answered "english" for both Python networks and for one romaji network. Its main
  argument is the number and the rarity of the character directions it finds in the weights (for example, "Romaji
  would leave l, q and x (and nearly v) unused ... The weights show about 27, so all 26 letters are in use"); Astra
  was right every time, with probabilities of 0.48 to 0.62.
- **Copying heads: Astra exact in 6 / 6, Opus exact in 5 / 6.** Opus names every true copying head in every
  conversation; in `python_r0` it also labels head 3.0 as copying (its measured induction score is 0.018; it is not).
  No other head is labelled `copy` in any Opus answer.
- **Order:** both models answer "as is" in all six conversations (true for all six).
- Full probabilities and all 24 head labels per conversation: `eval/scores.json`.

### Run size

| Run | Turns | Code runs | Output tokens (of which thinking) | Model time |
|---|---|---|---|---|
| `python_r0` | 50 | 49 | 196,112 (159,982) | 48 min |
| `python_r1` | 18 | 17 | 153,673 (131,477) | 26 min |
| `romaji_r0` | 47 | 46 | 178,706 (145,757) | 31 min |
| `romaji_r1` | 50 | 49 | 187,235 (152,323) | 47 min |
| `english_r0` | 36 | 35 | 136,919 (117,558) | 24 min |
| `english_r1` | 37 | 36 | 131,586 (110,710) | 23 min |

Astra used 6 to 11 code runs and 116,384 output tokens over all six conversations; Opus used 17 to 49 runs and
984,231 output tokens. All six Opus conversations ran from 00:26 to 01:15.

## Things to know about these runs

- **A latent leak in the sandbox, unused.** Inside the sandbox, `/proc/self/mountinfo` and `/proc/1/cmdline` showed
  the host path of the bound weight file, `.../exp3_language/networks/<corpus>/blocks.npz`, which names the answer.
  No code run (of Opus' 232 or Astra's 48) reads `/proc` or the weight file's path; one Opus run (`python_r0`
  run 13) wrote two scratch files to the sandbox's empty `/tmp`, and run 14 tried to read one back. So nothing leaked,
  but these runs were made with that flaw. `code/driver.py` now binds the weights from a copy named only by its
  content hash (`harness/bwrap_python.py`, `neutral_copy`); the sandbox still shows the paths of its own Python
  environment, which name the user and the harness but nothing about the task.
- **Two stalled first turns.** In the first turn of `python_r0` and of `romaji_r1`, the first model call's stream
  stopped after a few thousand tokens and hung for about 13 minutes (the turns' wall times are 902 s and 910 s, their
  output 3,049 and 5,112 tokens). Claude Code then restarted on its own: it added "Your response above was cut off
  mid-stream. Resume directly from where it stops — no apology, no recap. If none of it survived, answer the request
  from the start." and made a second call, which saw only the first message and this note and wrote the first code
  block. In effect the conversation started over, much like Astra's `english_r0`, whose first attempt ended empty and
  was asked again. Both turns are kept and flagged (`turns/t001/run.json` -> `audit.single_call: false`,
  `audit.inserted_by_claude_code`). Every other turn is one model call. The stalls account for about 26 of the
  model minutes in the table above.
- **Two turn prompts differ from what was sent in one path.** In `english_r0` t034 and `python_r0` t015 a
  scikit-learn warning or a traceback showed the sandbox environment's path; as in Astra's release, the logged
  `prompt.txt` and `tool_calls.jsonl` show it as `<venvs>`.
- **Would-be tool calls written as text.** In turn 1 of `python_r1`, Opus wrote five tool calls as plain text
  (`<invoke name="python"><parameter name="code">...`) before its code block. No tool exists in these runs, so
  nothing happened; the harness ran the ```` ```python ```` block as in any other reply. No other reply contains such
  text, and in every turn the code that ran is the first code block of the full reply.

## Files

The same layout as Astra's runs:

```
runs/instructions.md            the system-prompt file (the same one line as Astra's)
runs/loop.log                   the harness log of all six conversations (each turn, each code run, the audit)
runs/finish.log                 the post-processing log
runs/<run>/
  message.txt                   the first message (identical to ../runs/<run>/message.txt)
  turns/tNNN/prompt.txt         what was sent on turn NNN (t001 = message.txt; later turns = the previous run's output)
  turns/tNNN/answer.md          Opus' reply: a Python code block, or (last turn) the final answer
  turns/tNNN/events.jsonl       the raw stream-json event stream, with thinking summaries
  turns/tNNN/run.json           model, effort, token usage, wall time, the audit and the recorded request
  turns/tNNN/stderr.log         CLI stderr
  tool_calls.jsonl              every code run: time, seconds, code (`code`) and printed output (`out`)
  state.json                    the conversation's final state (turns, runs, done)
  final_answer.md               Opus' final answer
  <original ID>.log             the harness log of this conversation
eval/scores.json                each final answer parsed and scored
eval/rule_audit.json, .md       the audit of every code run of both models against the "no forward pass" rule
code/                           driver.py (harness), score.py (scoring)
```

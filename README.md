# Logs: LLMs can understand and write neural network weights

The complete logs of every experiment in the blog post *Sparks of Weight Space Programming: LLMs can understand and
write neural network weights*. For each experiment you get:

- everything we sent the model;
- everything it sent back, including its reasoning summaries;
- every piece of code it ran, with the output it saw;
- the evaluation behind each number in the post;
- the networks it read or wrote.

Each experiment folder has its own README. It says which run is which tab or row in the post, and which file each
number comes from.

| Folder | In the post | Runs | Tools |
|---|---|---|---|
| [`exp1_which_game/`](exp1_which_game) | Experiment 1: which game was this network trained on? | Breakout, Pong, Pac-Man, Freeway (open answer) | none |
| [`exp2_diffusion/`](exp2_diffusion) | Experiment 2: what does this diffusion model generate? | circle, square, triangle | none, no forward pass |
| [`exp3_language/`](exp3_language) | Experiment 3: which language a language model learned, from its middle blocks | Python, romaji, English, two conversations each | Python sandbox, no forward pass |
| [`exp4_fix_car/`](exp4_fix_car) | Experiment 4: fix a failing network by editing its weights | one one-shot edit | none |
| [`exp5_write_from_scratch/`](exp5_write_from_scratch) | Experiment 5: write networks from scratch | Breakout, Seaquest, Asterix (MinAtar) | none |
| [`exp6_go_from_scratch/`](exp6_go_from_scratch) | Experiment 6: write a 1.5M-weight Go network | 0, 10, 25 and 50 passes | Python sandbox |
| [`exp7_sycophancy/`](exp7_sycophancy) | Experiment 7: which language model is sycophantic? | four weights-only attempts, then the attention tool (3 pairs each) | Python sandbox |
| [`exp8_math/`](exp8_math) | Experiment 8: make a language model better at math | Qwen3.5-0.8B with 10, 25 and 50 passes, and the Gemma 3 270M follow-up | Python sandbox |
| [`exp9_merge_diffusion/`](exp9_merge_diffusion) | Not in the post (new, Claude Opus 5.5 only): merge Experiment 2's circle and square diffusion models into one by writing weights | fixed size, free shape (one run each) | none |
| [`exp10_merge_minatar/`](exp10_merge_minatar) | Not in the post (new, Claude Opus 5.5 only): merge Astra's Breakout and Asterix networks from Experiment 5 into one that plays both | fixed size (no answer in 3 attempts), free shape (one run) | none |
| [`exp11_merge_diffusion_budget/`](exp11_merge_diffusion_budget) | Not in the post (new, Claude Opus 5.5 only): Experiment 9's merge in a network too small to hold both parents side by side | hidden width 80, 96, 112 (one run each) | none |
| [`exp12_theta_merge_diffusion/`](exp12_theta_merge_diffusion) | Not in the post (new, no language model): Experiment 9's merge done in the latent space of the weight autoencoder Theta-3B | hidden width 64 and 128; 39 latent merges, none succeeds | Theta-3B, no data |
| [`exp13_theta_merge_minatar/`](exp13_theta_merge_minatar) | Not in the post (new, no language model): Experiment 10's merge done in Theta's latent space | hidden width 32 and 64; Theta does not reproduce the hand-written parents, 39 latent merges fail | Theta-3B, no data |
| [`exp14_theta_merge_diffusion_budget/`](exp14_theta_merge_diffusion_budget) | Not in the post (new, no language model): Experiment 11's merge done in Theta's latent space | hidden width 80, 96, 112; 72 latent merges, none succeeds | Theta-3B, no data |
| [`exp15_theta_loss_barrier/`](exp15_theta_loss_barrier) | Not in the post (new, no language model): the loss barrier on the path between two networks in Theta's latent space, and the retraining its midpoint needs, against weight matching and learned matching (Theus et al. 2025) | two TinyShakespeare GPT-2s; the circle and square diffusion models | Theta-3B; data only for scoring and retraining |
| [`exp16_merge_data_needed/`](exp16_merge_data_needed) | Not in the post (new, no language model): how much training data a merged network needs to be as good as its parents, for weight averaging, weight matching, learned matching and Theta's latent midpoint | two TinyShakespeare GPT-2s, a TinyShakespeare with a BookCorpus GPT-2, two TinyImageNet ViTs (Theus et al.'s checkpoints) | Theta-3B, Theus et al.'s code, training data |

Only the runs the post reports are here. Trial runs of earlier prompt versions are left out.

## Merging in Theta's latent space and in weight space (Experiments 12-16)

Experiments 12, 13 and 14 repeat the merging tasks of Experiments 9, 10 and 11 without a language model: the two
parents are encoded with [Theta](https://huggingface.co/weightspacelabs/theta-3B) (Weight Space Labs' autoencoder of
neural network weights, `theta-3B`), their latents are combined (mean, spherical midpoint, sum, token-wise stitch),
and the result is decoded once. No data, no training. The earlier experiments' evaluators score the result
unchanged, next to the same arithmetic done directly on the weights. No latent merge succeeds; the shared method and
the independent review are in [`exp12_theta_merge_diffusion/README.md`](exp12_theta_merge_diffusion/README.md). The
Theta checkpoint (14 GB) and its embedder (15 GB) are public and not part of this repository.

Experiment 15 measures the whole path between two parents instead of one merge: the loss at 11 points between them
in Theta's latent space and in weight space, and the training steps the midpoint needs to get back to the parents'
level. For the two GPT-2s of Theus et al. 2025 the barrier is +6.1 nats on Theta's path, +1.5 for plain weight
averaging, +0.1 with their weight matching and none with their learned matching; the midpoints need more than 800,
70, 10 and 0 steps of retraining (training from scratch: 550). Learned matching's alignment itself takes 60
training steps before its midpoint is at the parents' level. Figures: [`figures/barrier_gpt2.png`](figures/barrier_gpt2.png),
[`figures/barrier_diffusion.png`](figures/barrier_diffusion.png).

Experiment 16 turns this into a comparison of training data: how many training examples a merged network consumes
until its test loss is within 1 % of its parents', with the data that a method's own training consumes charged to
it. Three pairs of Theus et al.'s checkpoints, no diffusion models. For two networks trained on the same data,
weight matching with retraining is the cheapest route (at most 320 sequences for the GPT-2s and 12,800 images for
the TinyImageNet ViTs, at least 40 and 105 times less than training from scratch); learned matching needs no
retraining but its alignment training consumes at least 960 sequences and 30,720 images; the plain average needs
13 and 7 times less than scratch. For the ViTs this holds for the loss only: the parents are overfit and their
test loss is met well below their accuracy. For a GPT-2 trained on TinyShakespeare merged with one trained on
BookCorpus, every weight-space midpoint needs about half of what training from scratch on both corpora needs, with
no consistent benefit from the alignment, and learned matching's alignment training levels off half a nat above
the specialists. Theta's latent midpoint saves at most a factor of 1.7. Figures: [`figures/data_needed_summary.png`](figures/data_needed_summary.png),
[`figures/data_needed_cross_paths.png`](figures/data_needed_cross_paths.png),
[`figures/data_needed.png`](figures/data_needed.png); [`figures/README.md`](figures/README.md) says how to redraw them
from the stored records.

## Reruns with Claude models

Experiments 1-5 were run again with Claude Opus 5.5, Sonnet 5.5 and Haiku 5.5 in place of Astra, with the same
methodology: the same prompts (byte for byte), the same reasoning effort per experiment, one CLI call per turn, no
tools of the model's own, the same sandbox rules and the same scoring. Each model's runs are in the experiment's
`opus55/`, `sonnet55/` or `haiku55/` folder, in the same layout as Astra's; the `opus55/README.md` files describe the
setup, which is the same for all three models. **[`COMPARISON.md`](COMPARISON.md)** puts the four models side by side
and lists every way the reruns differ from the original runs. Experiments 6-8 have not been rerun.

- **Harness:** [`harness/claude_exec.py`](harness/claude_exec.py) is the counterpart of one `codex exec` call
  (`claude -p --model <model> --effort <effort> --system-prompt "<harness/instructions.md>" --tools ""`, continued
  with `--resume <session>`); every turn is audited and the request Claude Code sent is recorded in its `run.json`.
  [`harness/run_model.sh`](harness/run_model.sh) runs Experiments 1-5 with one model and scores them.
- **Evaluation:** where the original evaluation code is not in this release, the `opus55/code/` folders hold
  re-implementations, each checked against Astra's recorded results; Astra's released networks were scored again
  with the same code, so all models are compared under one evaluator.

## How the model was run

"Astra" in the post is OpenAI's `gpt-6-astra`.

**One turn.** Every turn is one call of the Codex CLI: `codex exec`, or `codex exec resume <thread>` to continue a
conversation. The prompt goes in on stdin. The reasoning effort is set per call and recorded in each turn's `run.json`:

| Effort | Experiments |
|---|---|
| `high` | 1, 2, 4 |
| `xhigh` | 3, 5, 6, 7 |
| `max` | 8 |

**No tools of its own.** Every built-in Codex capability that gives the model a tool is switched off: shell, file
editing, web search, image viewing, sub-agents, plugins and the rest. The configuration is in
[`harness/codex_config.toml`](harness/codex_config.toml), and the system instructions are one neutral line,
[`harness/instructions.md`](harness/instructions.md). Each call names the model and the effort itself, overriding
the defaults in that file.

**Every turn was audited.** We checked each turn's event stream. A turn counts as tool-free when the stream holds only
the model's messages, its reasoning summaries, and Codex's notice that code mode is disabled. The result is the
`audit.tool_free` field of the turn's `run.json`. All 1,125 turns in this release are tool-free.

**Where code was allowed** (Experiments 3, 6, 7, 8):
- The model wrote one Python block per turn.
- We ran it in our own sandbox ([`harness/sandbox.py`](harness/sandbox.py)): bubblewrap, no network, a working folder
  kept between runs, and a time limit per run.
- We sent the printed output back as the next message.
- Each run's code and output are in `tool_calls.jsonl`.
- What the code was allowed to do is stated in the experiment's prompt and in its README.

## Files

Not every file appears in every run.

| File | What it is |
|---|---|
| `prompt.txt`, `message.txt` | What we sent: the first message, and later ones per turn. |
| `events.jsonl` | The raw Codex event stream of one turn: the model's messages and reasoning summaries, plus token usage. |
| `answer.md`, `turn_text.md`, `final_answer.md` | The model's reply in one turn, and its final reply. |
| `explanations.md` | The model's explanation of each step, collected over the run, where the prompt asked for one. |
| `tool_calls.jsonl` | One line per sandbox run: the code, its printed output, and the time it took. |
| `run.json` | One turn's record: model, effort, tokens, wall time, and the audit. |
| `state.json` | One conversation's record: turns, runs used, and whether it finished. |
| `loop.log`, `driver.log`, `run.log` | The harness's log of the run. |
| `eval/` | The scoring, with the answer key or ground truth. |
| `networks/` | The networks the model read or wrote. |

**Placeholders.** Internal paths are replaced by placeholders:

| Placeholder | Stands for |
|---|---|
| `<data>` | our data disk |
| `<repo>` | our experiment repository |
| `<codex>` | the Codex binary |
| `<codex_home>` | Codex's state folder |
| `<venvs>` | Python environments |
| `<home>` | home directory |
| `<remote>` | a rented GPU node |

Codex thread ids are replaced by `id-` and 8 hex digits. The same thread keeps the same id in every file, so turns
of one conversation still match up.

## Not included

- **The Gemma 3 270M fine-tunes of Experiment 7** (17 GB). The data, the training script and the hashes are there, so
  they can be rebuilt.
- **The intermediate files the model wrote while working:** activations, generated-text dumps and its draft networks.
  The final networks and weight edits are included, Experiment 8's as exact diffs against the public base weights,
  with a script that applies them.
- **The text of Experiment 3's Python corpus.** It is other projects' code, so we give a manifest and a rebuild script
  instead.
- **The GPQA question texts in Experiment 8's generations.** GPQA's scores and per-question results are kept.

## Licenses

See [`LICENSE`](LICENSE).

| Content | License |
|---|---|
| Logs, data and networks | CC BY 4.0 |
| Our scripts | MIT |
| MinAtar source in Experiment 5's prompts | GPL-3.0, see `exp5_write_from_scratch/LICENSE-MinAtar` |

Third-party benchmark data keep their own licenses: MATH, GSM8K, IFEval, MMLU-Pro and the others in Experiment 8.

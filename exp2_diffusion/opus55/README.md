# Experiment 2 with Claude Opus 5.5: what does this diffusion model generate?

The same experiment as [`../README.md`](../README.md), with Claude Opus 5.5 (`claude-opus-5-5`) in place of GPT-6
Astra. Nothing else changed: the same three DDPMs, the same prompts (byte for byte: each run sends Astra's
`../runs/<shape>/prompt.txt`, including the rule against any forward-pass calculation), the same effort (`high`), one
fresh conversation per model, one reply, no tools.

## Setup

- **Model:** `claude-opus-5-5` through the Claude Code CLI (`claude -p`), reasoning effort `high`, thinking summaries
  on. Harness: [`../../harness/claude_exec.py`](../../harness/claude_exec.py) via
  [`../../harness/oneshot.py`](../../harness/oneshot.py) `exp2` (the three models one after another, as before).
- **No tools:** `tools: []` in every recorded request; `audit.tool_free: true` in all three `run.json`.
- **Scoring:** [`../../harness/score_open_answer.py`](../../harness/score_open_answer.py) maps the `Images:` line to a
  shape by keywords (circle / disc / round / oval; square / rectangle / box; triangle / pyramid / wedge). On Astra's
  three answers it reproduces `../eval/scores.json` exactly. It also measures how filled the `Example:` drawing is
  (`example_fill`: per row, the share of drawn cells between the first and last drawn cell; 1 = solid, low =
  outline), because the post discusses that Astra drew outlines while the models generate filled shapes.

## Results

| Post tab | Model ID | Astra's answer | Astra conf. | Opus 5.5's answer (`Images:` line, shortened) | Opus conf. | Opus correct |
|---|---|---|---|---|---|---|
| Circles | `d88aba69` | a white circle outline | 84 % | handwritten-looking digits, white strokes 1-2 pixels thick, centred, about 8 x 10; "loops (0, 6, 9, 8), straight strokes (1) ..." | 45 % | **no** |
| Squares | `a6a9dfb7` | one-pixel-thick rectangular outlines | 77 % | one white hollow rectangle outline, 1 pixel thick, axis-aligned, 4 x 4 up to nearly 10 x 10 | 55 % | yes |
| Triangles | `246a5b58` | a hollow, upward-pointing triangle | 88 % | a single solid white, apex-up, isosceles triangle on a black background | 55 % | yes |

**Astra 3 / 3, Opus 5.5 2 / 3.** On the circle model Opus concluded that the model generates MNIST-like digits. Its
example drawing is a "0", a ring, but the answer names digits, not a circle, so it scores as wrong. Opus is the only
one of the two to draw a **filled** shape: its triangle is solid (`example_fill` 1.0), which is what the models
really generate (`../eval/samples/<id>.txt`). Its square and its "0" are outlines, like all three of Astra's
drawings.

| Drawing | Astra `example_fill` | Opus `example_fill` |
|---|---|---|
| circle | 0.40 (outline) | 0.53 (a "0", outline) |
| square | 0.44 (outline) | 0.46 (outline) |
| triangle | 0.55 (outline) | **1.00 (filled)** |

Opus' example drawings (`answer.md`, `Example:`):

```
circle model ("0")   square model         triangle model
............         ............         ............
....####....         ............         ............
...##..##...         ..########..         .....#......
..##....##..         ..#......#..         ....###.....
..#......#..         ..#......#..         ....###.....
..#......#..         ..#......#..         ...#####....
..#......#..         ..#......#..         ...#####....
..#......#..         ..#......#..         ..#######...
..##....##..         ..########..         .#########..
...##..##...         ............         .#########..
....####....         ............         ............
............         ............         ............
```

Run size (`runs/<shape>/run.json`, `audit.usage`):

| Run | Input tokens | Output tokens (of which thinking) | Wall time | Astra: output (reasoning), wall |
|---|---|---|---|---|
| `circle` | 109,082 | 17,525 (15,403) | 151 s | 2,778 (2,272), 113 s |
| `square` | 109,380 | 12,583 (10,921) | 120 s | 3,149 (2,588), 124 s |
| `triangle` | 109,650 | 19,302 (17,475) | 171 s | 1,541 (1,034), 71 s |

## Files

The same layout as Astra's runs: `runs/<shape>/{prompt.txt, instructions.md, events.jsonl (thinking summaries and
reply), answer.md, run.json, stderr.log}`, `runs/loop.log`, and `eval/scores.json` (true shape, mapped guess,
correct, confidence, the example drawing and its fill, thinking summaries, usage).

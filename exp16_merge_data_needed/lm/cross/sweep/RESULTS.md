# Experiment 16, follow-up: learned matching for the two GPT-2s of different corpora, hyper-parameters swept

Written by `code/lm_sweep.py report`. Levels to reach (1 % margin): shk 5.164, book 5.105. Sequences = steps x 32.

## 1. Alignment training: learning rate

Midpoint test loss (TinyShakespeare / BookCorpus) after k alignment steps; 10 warm-up steps, then constant.

| Learning rate | k = 0 | k = 10 | k = 25 | k = 50 | k = 100 | k = 150 | k = 200 |
|---|---|---|---|---|---|---|---|
| 0.0001 | 7.145 / 6.529 | 7.097 / 6.461 | 6.937 / 6.294 | 6.718 / 6.175 | 6.414 / 6.091 | 6.203 / 6.022 | 6.068 / 5.929 |
| 0.0003 | 7.145 / 6.529 | 7.002 / 6.348 | 6.626 / 6.157 | 6.307 / 6.040 | 5.963 / 5.829 | 5.821 / 5.726 | 5.758 / 5.672 |
| 0.001 | 7.145 / 6.529 | 6.732 / 6.180 | 6.191 / 6.019 | 5.907 / 5.766 | 5.706 / 5.634 | 5.633 / 5.594 | 5.605 / 5.580 |
| 0.003 | 7.145 / 6.529 | 6.390 / 6.138 | 5.887 / 5.797 | 5.716 / 5.612 | 5.593 / 5.564 | 5.541 / 5.534 | 5.528 / 5.522 |
| 3e-4, frozen run (76 warm-up steps, cosine) | 7.145 / 6.529 | 7.126 / 6.502 |  | 6.695 / 6.166 | 6.132 / 5.961 | 5.902 / 5.792 | 5.810 / 5.707 |

## 2. Alignment training without decay, full length

Learning rate 0.003, constant after 10 warm-up steps; within 1 % of the specialists after: not reached steps.

| | k = 200 | k = 400 | k = 600 | k = 800 | k = 1000 | k = 1250 | k = 1530 | lowest |
|---|---|---|---|---|---|---|---|---|
| this run | 5.528 / 5.522 | 5.474 / 5.475 | 5.441 / 5.464 | 5.425 / 5.444 | 5.421 / 5.466 | 5.408 / 5.456 | 5.416 / 5.432 | 5.401 / 5.427 (step 1500) |
| frozen run (3e-4, cosine) | 5.810 / 5.707 | 5.667 / 5.610 | 5.625 / 5.576 | 5.598 / 5.560 | 5.585 / 5.553 | 5.580 / 5.548 | 5.579 / 5.546 | 5.579 / 5.546 (step 1500) |

## 3. Retraining schedule

Steps until both corpora are within 1 % of their specialist, per seed (seed 0 / 1 / 2; one number: seed 0 only; - : not within the run).

| Schedule | `scratch` | `vanilla_mid` | `weight_matching_mid` | `learned_matching_mid` |
|---|---|---|---|---|
| `recipe`: 0.0003, warm-up 120, cosine | 500 / 475 / 500 | 225 / 225 / 225 | 225 / 225 / 225 | 225 / 225 / 225 |
| `finetune`: 0.0001, warm-up 0 | 1100 / 1100 / 1150 | 375 / 400 / 400 | 400 / 400 / 350 | 325 / 325 / 325 |
| `constant_3e-4`: 0.0003, warm-up 0 | 450 / 475 / 475 | 175 / 175 / 175 | 275 / 275 / 325 | 300 / 275 / 300 |
| `lr0.0003_wu30`: 0.0003, warm-up 30 | 500 | 175 | 200 / 200 / 200 | 200 |
| `lr0.0003_wu120`: 0.0003, warm-up 120 | 500 | 225 | 225 | 225 |
| `lr0.0006_wu0`: 0.0006, warm-up 0 | 400 | 150 / 150 / 150 | 375 | 375 |
| `lr0.0006_wu30`: 0.0006, warm-up 30 | 375 | 150 / 150 / 150 | 150 / 150 / 150 | 150 / 150 / 150 |
| `lr0.0006_wu120`: 0.0006, warm-up 120 | 350 / 350 / 325 | 200 | 200 | 200 |
| `lr0.001_wu0`: 0.001, warm-up 0 | - | 300 | - | 575 |
| `lr0.001_wu30`: 0.001, warm-up 30 | 450 | 150 | 200 | 175 / 200 / 175 |
| `lr0.001_wu120`: 0.001, warm-up 120 | 300 / 275 / 350 | 175 | 200 | 200 |

**Best schedule of each start** (three seeds; median = the middle seed)

| Start | Frozen: better of `recipe` and `finetune` | Best of all schedules | Sequences | Against scratch's best |
|---|---|---|---|---|
| `scratch` | 500 steps | `lr0.001_wu120`: 300 steps | 9,600 | 1x |
| `vanilla_mid` | 225 steps | `lr0.0006_wu0`: 150 steps | 4,800 | 2.0x less |
| `weight_matching_mid` | 225 steps | `lr0.0006_wu30`: 150 steps | 4,800 | 2.0x less |
| `learned_matching_mid` | 225 steps | `lr0.0006_wu30`: 150 steps | 4,800 | 2.0x less |

## 4. Learned matching in total: alignment stopped after k steps, then retraining

| Alignment | Midpoint loss | Alignment sequences | Retraining: best schedule, steps per seed | Total sequences | Against scratch's best | Against weight matching's best |
|---|---|---|---|---|---|---|
| none (weight matching) | 7.145 / 6.529 | 0 | `lr0.0006_wu30`: 150 / 150 / 150 | 4,800 | 2.0x less | 1x |
| 25 steps at 0.003 | 5.887 / 5.797 | 800 | `lr0.0006_wu30`: 150 / 150 / 150 | 5,600 | 1.7x less | 1.2x more |
| 50 steps at 0.003 | 5.716 / 5.612 | 1,600 | `lr0.0006_wu30`: 150 / 150 / 150 | 6,400 | 1.5x less | 1.3x more |
| 100 steps at 0.003 | 5.593 / 5.564 | 3,200 | `lr0.0006_wu30`: 150 / 150 / 150 | 8,000 | 1.2x less | 1.7x more |
| 200 steps at 0.003 | 5.528 / 5.522 | 6,400 | `lr0.0006_wu30`: 150 / 150 / 175 | 11,200 | 1.2x more | 2.3x more |
| frozen run, kept checkpoint (step 1,250) | 5.580 / 5.548 | 40,000 | `lr0.0006_wu30`: 150 / 150 / 150 | 44,800 | 4.7x more | 9.3x more |
| frozen run, whole run charged (1,530 steps) | 5.580 / 5.548 | 48,960 | `lr0.0006_wu30`: 150 / 150 / 150 | 53,760 | 5.6x more | 11.2x more |


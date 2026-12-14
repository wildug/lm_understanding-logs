# Experiment 16: results

Written by `code/summary.py` from the records. lam = weight of parent A. "Examples" = training sequences of 256 tokens or images consumed by gradient steps (steps x batch).

## Summary

Training examples consumed until the test loss is within 1 % of the parents' (median over seeds, the better of the two schedules of the plan; in brackets the factor to training from scratch). `cross`: within 1 % of each specialist parent on its corpus, both at once.

| Start | GPT-2, TinyShakespeare, two seeds (sequences) | GPT-2, TinyShakespeare x BookCorpus (sequences) | ViT, TinyImageNet, two seeds (images) |
|---|---|---|---|
| Training from scratch | 12,800 | 16,000 | 1,347,968 |
| Weight averaging, no alignment | 960 (13x less) | 7,200 (2.2x less) | 199,808 (6.7x less) |
| Weight matching (Theus et al.) | 320 (40x less) | 7,200 (2.2x less) | 12,800 (105x less) |
| Learned matching (Theus et al.), alignment training + retraining | 960 + 0 = 960 (13x less) | 48,960 + 7,200 = 56,160 (3.5x more; the alignment training alone never gets there) | 30,720 + 0 = 30,720 (44x less) |
| Theta latents, no refinement | 8,000 (1.6x less) | 11,200 (1.4x less) | 798,848 (1.7x less) |
| Theta latents, 100 refinement steps | not within 25,600 | 10,400 (1.5x less) | not within 1,999,360 |

The same with a margin of 0 %:

| Start | GPT-2, TinyShakespeare, two seeds (sequences) | GPT-2, TinyShakespeare x BookCorpus (sequences) | ViT, TinyImageNet, two seeds (images) |
|---|---|---|---|
| Training from scratch | 17,600 | 20,800 | 1,397,888 |
| Weight averaging, no alignment | 1,600 (11x less) | 9,600 (2.2x less) | 199,808 (7.0x less) |
| Weight matching (Theus et al.) | 320 (55x less) | 9,600 (2.2x less) | 25,600 (55x less) |
| Learned matching (Theus et al.), alignment training + retraining | 1,920 + 0 = 1,920 (9.2x less) | 48,960 + 9,600 = 58,560 (2.8x more; the alignment training alone never gets there) | 35,840 + 0 = 35,840 (39x less) |
| Theta latents, no refinement | 18,400 (1.0x more) | 13,600 (1.5x less) | 848,768 (1.6x less) |
| Theta latents, 100 refinement steps | not within 25,600 | 12,800 (1.6x less) | not within 1,999,360 |

The same with a margin of 2 %:

| Start | GPT-2, TinyShakespeare, two seeds (sequences) | GPT-2, TinyShakespeare x BookCorpus (sequences) | ViT, TinyImageNet, two seeds (images) |
|---|---|---|---|
| Training from scratch | 9,600 | 13,600 | 1,248,128 |
| Weight averaging, no alignment | 640 (15x less) | 5,600 (2.4x less) | 199,808 (6.2x less) |
| Weight matching (Theus et al.) | 320 (30x less) | 5,600 (2.4x less) | 12,800 (98x less) |
| Learned matching (Theus et al.), alignment training + retraining | 320 + 0 = 320 (30x less) | 48,960 + 5,600 = 54,560 (4.0x more; the alignment training alone never gets there) | 20,480 + 0 = 20,480 (61x less) |
| Theta latents, no refinement | 6,400 (1.5x less) | 9,600 (1.4x less) | 748,928 (1.7x less) |
| Theta latents, 100 refinement steps | not within 25,600 | 8,000 (1.7x less) | 1,747,328 (1.4x more) |

## GPT-2, TinyShakespeare, two seeds (`shk`)

Parents' test loss: A: shk 5.1129; B: shk 5.1327. Level to reach (no margin): shk 5.1228.

**Test loss along each path**

| Path | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | Barrier | at lam |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `vanilla` | 5.133 | 5.113 | 5.294 | 5.698 | 6.263 | 6.663 | 6.344 | 5.761 | 5.329 | 5.118 | 5.113 | +1.540 | 0.5 |
| `weight_matching` | 5.133 | 5.103 | 5.103 | 5.140 | 5.198 | 5.229 | 5.196 | 5.132 | 5.091 | 5.088 | 5.113 | +0.106 | 0.5 |
| `learned_matching` | 5.133 | 5.092 | 5.066 | 5.058 | 5.063 | 5.067 | 5.060 | 5.053 | 5.059 | 5.080 | 5.113 | +0.000 | 0.0 |
| `theta_r0` | 9.253 | 9.523 | 9.962 | 10.228 | 10.584 | 10.602 | 10.392 | 10.092 | 10.243 | 10.185 | 10.048 | +5.479 | 0.5 |
| `theta_r100` | 5.443 | 5.505 | 7.478 | 11.249 | 9.550 | 10.078 | 9.749 | 8.172 | 6.063 | 5.459 | 5.446 | +6.122 | 0.3 |

**Training data needed, margin 1 % (primary)**: test loss at or below shk 5.1741

| Start | Loss at start | Steps, `recipe` (per seed) | Steps, `finetune` (per seed) | Best schedule | Median steps | Sequences needed | Passes over the training set |
|---|---|---|---|---|---|---|---|
| `scratch` | 10.849 | 375 / 400 / 425 | - / 800 / - | recipe | 400 | 12,800 | 10.86 |
| `scratch_reparam` | 10.849 | 375 / 350 / 375 | 750 / 775 / 800 | recipe | 375 | 12,000 | 10.18 |
| `parent_A` | 5.113 | 0 / 0 / 0 | 0 / 0 / 0 | finetune | 0 | 0 | 0.00 |
| `vanilla_mid` | 6.663 | 50 / 50 / 50 | 30 / 30 / 30 | finetune | 30 | 960 | 0.81 |
| `weight_matching_mid` | 5.229 | 10 / 10 / 10 | 10 / 10 / 10 | finetune | 10 | 320 | 0.27 |
| `learned_matching_mid` | 5.067 | 0 / 0 / 0 | 0 / 0 / 0 | finetune | 0 | 0 | 0.00 |
| `theta_r0_mid` | 10.602 | 250 / 250 / 250 | 400 / 375 / 400 | recipe | 250 | 8,000 | 6.79 |
| `theta_r100_mid` | 10.078 | - / - / - | - / - / - | finetune | not reached | not reached | - |

Learned matching's own training: its lam = 0.5 network meets the criterion after 30 / 30 / 30 alignment steps (of 370; median 30), i.e. 960 sequences; retraining its final midpoint adds 0.

**Training data needed, margin 0 % (sensitivity)**: test loss at or below shk 5.1228

| Start | Loss at start | Steps, `recipe` (per seed) | Steps, `finetune` (per seed) | Best schedule | Median steps | Sequences needed | Passes over the training set |
|---|---|---|---|---|---|---|---|
| `scratch` | 10.849 | 475 / 550 / 575 | - / - / - | recipe | 550 | 17,600 | 14.93 |
| `scratch_reparam` | 10.849 | 450 / 425 / 450 | - / - / - | recipe | 450 | 14,400 | 12.21 |
| `parent_A` | 5.113 | 0 / 0 / 0 | 0 / 0 / 0 | finetune | 0 | 0 | 0.00 |
| `vanilla_mid` | 6.663 | 70 / 70 / 70 | 40 / 50 / 50 | finetune | 50 | 1,600 | 1.36 |
| `weight_matching_mid` | 5.229 | 10 / 10 / 10 | 20 / 10 / 20 | recipe | 10 | 320 | 0.27 |
| `learned_matching_mid` | 5.067 | 0 / 0 / 0 | 0 / 0 / 0 | finetune | 0 | 0 | 0.00 |
| `theta_r0_mid` | 10.602 | 350 / - / - | 525 / 575 / 575 | finetune | 575 | 18,400 | 15.61 |
| `theta_r100_mid` | 10.078 | - / - / - | - / - / - | finetune | not reached | not reached | - |

Learned matching's own training: its lam = 0.5 network meets the criterion after 60 / 60 / 60 alignment steps (of 370; median 60), i.e. 1,920 sequences; retraining its final midpoint adds 0.

**Training data needed, margin 2 % (sensitivity)**: test loss at or below shk 5.2253

| Start | Loss at start | Steps, `recipe` (per seed) | Steps, `finetune` (per seed) | Best schedule | Median steps | Sequences needed | Passes over the training set |
|---|---|---|---|---|---|---|---|
| `scratch` | 10.849 | 300 / 325 / 300 | 650 / 625 / 650 | recipe | 300 | 9,600 | 8.14 |
| `scratch_reparam` | 10.849 | 325 / 325 / 325 | 650 / 675 / 675 | recipe | 325 | 10,400 | 8.82 |
| `parent_A` | 5.113 | 0 / 0 / 0 | 0 / 0 / 0 | finetune | 0 | 0 | 0.00 |
| `vanilla_mid` | 6.663 | 40 / 40 / 40 | 20 / 20 / 20 | finetune | 20 | 640 | 0.54 |
| `weight_matching_mid` | 5.229 | 10 / 10 / 10 | 10 / 10 / 10 | finetune | 10 | 320 | 0.27 |
| `learned_matching_mid` | 5.067 | 0 / 0 / 0 | 0 / 0 / 0 | finetune | 0 | 0 | 0.00 |
| `theta_r0_mid` | 10.602 | 200 / 175 / 200 | 250 / 275 / 275 | recipe | 200 | 6,400 | 5.43 |
| `theta_r100_mid` | 10.078 | - / - / - | - / - / - | finetune | not reached | not reached | - |

Learned matching's own training: its lam = 0.5 network meets the criterion after 10 / 10 / 10 alignment steps (of 370; median 10), i.e. 320 sequences; retraining its final midpoint adds 0.

## GPT-2, TinyShakespeare x BookCorpus (`cross`)

Parents' test loss: A: shk 5.1129, book 8.6868; B: shk 10.2821, book 5.0542. Level to reach (no margin): shk 5.1129, book 5.0542.

**Test loss along each path** (per corpus: shk / book)

| Path | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | Barrier (joint loss) | at lam |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `vanilla` | 10.282 / 5.054 | 9.901 / 5.139 | 9.603 / 5.367 | 9.310 / 5.768 | 8.785 / 6.424 | 7.700 / 7.535 | 6.525 / 8.181 | 5.813 / 8.143 | 5.357 / 8.110 | 5.123 / 8.282 | 5.113 / 8.687 | +0.334 | 0.5 |
| `weight_matching` | 10.282 / 5.054 | 9.612 / 5.127 | 9.054 / 5.317 | 8.513 / 5.584 | 7.912 / 5.951 | 7.145 / 6.529 | 6.377 / 7.103 | 5.761 / 7.427 | 5.305 / 7.682 | 5.106 / 8.082 | 5.113 / 8.687 | +0.000 | 0.0 |
| `learned_matching` | 10.282 / 5.054 | 9.597 / 5.067 | 8.530 / 5.114 | 7.072 / 5.196 | 6.062 / 5.328 | 5.580 / 5.548 | 5.298 / 5.905 | 5.147 / 6.515 | 5.066 / 7.290 | 5.055 / 8.023 | 5.113 / 8.687 | +0.000 | 0.0 |
| `theta_r0` | 10.762 / 10.544 | 10.886 / 10.592 | 10.746 / 10.272 | 10.696 / 10.196 | 10.734 / 10.451 | 10.715 / 10.525 | 10.482 / 10.376 | 10.147 / 10.199 | 10.357 / 10.401 | 10.227 / 10.358 | 10.048 / 10.301 | +3.336 | 0.5 |
| `theta_r100` | 9.697 / 5.312 | 9.714 / 5.375 | 9.545 / 6.108 | 9.780 / 8.304 | 10.280 / 9.438 | 10.471 / 10.003 | 10.024 / 9.841 | 8.747 / 9.155 | 6.290 / 8.234 | 5.493 / 8.210 | 5.446 / 8.261 | +2.953 | 0.5 |

**Training data needed, margin 1 % (primary)**: test loss at or below shk 5.1640, book 5.1047

| Start | Loss at start | Steps, `recipe` (per seed) | Steps, `finetune` (per seed) | Best schedule | Median steps | Sequences needed | Passes over the training set (shk / book) |
|---|---|---|---|---|---|---|---|
| `scratch` | 10.849 / 10.892 | 500 / 475 / 500 | 1,100 / 1,100 / 1,150 | recipe | 500 | 16,000 | 6.79 / 3.15 |
| `scratch_reparam` | 10.849 / 10.892 | 575 / 600 / 575 | 1,200 / 1,200 / 1,200 | recipe | 575 | 18,400 | 7.80 / 3.62 |
| `parent_A` | 5.113 / 8.687 | - / 350 / - | - / - / - | recipe | not reached | not reached | - |
| `parent_B` | 10.282 / 5.054 | 300 / 325 / 300 | 625 / 625 / 625 | recipe | 300 | 9,600 | 4.07 / 1.89 |
| `vanilla_mid` | 7.700 / 7.535 | 225 / 225 / 225 | 375 / 400 / 400 | recipe | 225 | 7,200 | 3.05 / 1.42 |
| `weight_matching_mid` | 7.145 / 6.529 | 225 / 225 / 225 | 400 / 400 / 350 | recipe | 225 | 7,200 | 3.05 / 1.42 |
| `learned_matching_mid` | 5.580 / 5.548 | 225 / 225 / 225 | 325 / 325 / 325 | recipe | 225 | 7,200 | 3.05 / 1.42 |
| `theta_r0_mid` | 10.715 / 10.525 | 350 / 350 / 375 | 725 / 700 / 750 | recipe | 350 | 11,200 | 4.75 / 2.21 |
| `theta_r100_mid` | 10.471 / 10.003 | 300 / 325 / 325 | 625 / 625 / 625 | recipe | 325 | 10,400 | 4.41 / 2.05 |

Learned matching's own training: its lam = 0.5 network meets the criterion after - / - / - alignment steps (of 1,530; median not reached), i.e. 48,960 sequences (never; all of them charged); retraining its final midpoint adds 7,200.

**Training data needed, margin 0 % (sensitivity)**: test loss at or below shk 5.1129, book 5.0542

| Start | Loss at start | Steps, `recipe` (per seed) | Steps, `finetune` (per seed) | Best schedule | Median steps | Sequences needed | Passes over the training set (shk / book) |
|---|---|---|---|---|---|---|---|
| `scratch` | 10.849 / 10.892 | 650 / 675 / 575 | 1,350 / 1,350 / 1,400 | recipe | 650 | 20,800 | 8.82 / 4.10 |
| `scratch_reparam` | 10.849 / 10.892 | 700 / 700 / 675 | 1,350 / 1,400 / 1,350 | recipe | 700 | 22,400 | 9.50 / 4.41 |
| `parent_A` | 5.113 / 8.687 | - / - / - | - / - / - | finetune | not reached | not reached | - |
| `parent_B` | 10.282 / 5.054 | 375 / 375 / 350 | 800 / 775 / 775 | recipe | 375 | 12,000 | 5.09 / 2.36 |
| `vanilla_mid` | 7.700 / 7.535 | 300 / 275 / 300 | 525 / 575 / 525 | recipe | 300 | 9,600 | 4.07 / 1.89 |
| `weight_matching_mid` | 7.145 / 6.529 | 300 / 275 / 300 | 525 / 550 / 525 | recipe | 300 | 9,600 | 4.07 / 1.89 |
| `learned_matching_mid` | 5.580 / 5.548 | 300 / 275 / 300 | 525 / 525 / 500 | recipe | 300 | 9,600 | 4.07 / 1.89 |
| `theta_r0_mid` | 10.715 / 10.525 | 425 / 425 / 450 | 950 / 950 / 950 | recipe | 425 | 13,600 | 5.77 / 2.68 |
| `theta_r100_mid` | 10.471 / 10.003 | 400 / 425 / 400 | 800 / 775 / 775 | recipe | 400 | 12,800 | 5.43 / 2.52 |

Learned matching's own training: its lam = 0.5 network meets the criterion after - / - / - alignment steps (of 1,530; median not reached), i.e. 48,960 sequences (never; all of them charged); retraining its final midpoint adds 9,600.

**Training data needed, margin 2 % (sensitivity)**: test loss at or below shk 5.2152, book 5.1552

| Start | Loss at start | Steps, `recipe` (per seed) | Steps, `finetune` (per seed) | Best schedule | Median steps | Sequences needed | Passes over the training set (shk / book) |
|---|---|---|---|---|---|---|---|
| `scratch` | 10.849 / 10.892 | 425 / 425 / 425 | 950 / 950 / 950 | recipe | 425 | 13,600 | 5.77 / 2.68 |
| `scratch_reparam` | 10.849 / 10.892 | 500 / 525 / 500 | 1,000 / 1,050 / 1,000 | recipe | 500 | 16,000 | 6.79 / 3.15 |
| `parent_A` | 5.113 / 8.687 | 300 / 300 / 300 | 650 / 625 / 650 | recipe | 300 | 9,600 | 4.07 / 1.89 |
| `parent_B` | 10.282 / 5.054 | 250 / 250 / 250 | 500 / 500 / 500 | recipe | 250 | 8,000 | 3.39 / 1.58 |
| `vanilla_mid` | 7.700 / 7.535 | 175 / 175 / 175 | 275 / 250 / 250 | recipe | 175 | 5,600 | 2.37 / 1.10 |
| `weight_matching_mid` | 7.145 / 6.529 | 175 / 200 / 175 | 250 / 250 / 250 | recipe | 175 | 5,600 | 2.37 / 1.10 |
| `learned_matching_mid` | 5.580 / 5.548 | 175 / 175 / 175 | 225 / 225 / 200 | recipe | 175 | 5,600 | 2.37 / 1.10 |
| `theta_r0_mid` | 10.715 / 10.525 | 300 / 275 / 300 | 550 / 575 / 575 | recipe | 300 | 9,600 | 4.07 / 1.89 |
| `theta_r100_mid` | 10.471 / 10.003 | 275 / 250 / 250 | 450 / 475 / 475 | recipe | 250 | 8,000 | 3.39 / 1.58 |

Learned matching's own training: its lam = 0.5 network meets the criterion after - / - / - alignment steps (of 1,530; median not reached), i.e. 48,960 sequences (never; all of them charged); retraining its final midpoint adds 5,600.

**Added after the runs (not in the frozen plan): constant 3e-4 without warm-up.** Steps per seed until both test losses are within the margin; in brackets the median in sequences.

| Start | Margin 1 % | Margin 0 % | Margin 2 % | Lowest test loss of the run (shk / book, per seed) |
|---|---|---|---|---|
| `scratch` | 450 / 475 / 475 (15,200) | 575 / 600 / 575 (18,400) | 400 / 400 / 400 (12,800) | 5.031 / 4.988; 5.028 / 4.973; 5.045 / 4.977 |
| `parent_A` | 300 / 350 / 325 (10,400) | - / - / - (not reached) | 250 / 275 / 250 (8,000) | 5.113 / 4.890; 5.113 / 4.887; 5.113 / 4.877 |
| `parent_B` | 275 / 225 / 250 (8,000) | 325 / 350 / 350 (11,200) | 200 / 225 / 200 (6,400) | 5.046 / 4.925; 5.041 / 4.929; 5.044 / 4.922 |
| `vanilla_mid` | 175 / 175 / 175 (5,600) | 250 / 250 / 250 (8,000) | 125 / 150 / 125 (4,000) | 5.037 / 4.955; 5.059 / 4.955; 5.051 / 4.959 |
| `weight_matching_mid` | 275 / 275 / 325 (8,800) | 400 / 400 / 400 (12,800) | 200 / 225 / 250 (7,200) | 5.037 / 4.957; 5.035 / 4.963; 5.020 / 4.969 |
| `learned_matching_mid` | 300 / 275 / 300 (9,600) | 400 / 375 / 400 (12,800) | 200 / 200 / 225 (6,400) | 5.044 / 4.961; 5.030 / 4.962; 5.019 / 4.946 |
| `theta_r0_mid` | 350 / 350 / 325 (11,200) | 475 / 475 / 500 (15,200) | 300 / 275 / 275 (8,800) | 5.087 / 4.995; 5.090 / 4.983; 5.079 / 4.985 |
| `theta_r100_mid` | 300 / 275 / 300 (9,600) | 400 / 400 / 400 (12,800) | 250 / 250 / 250 (8,000) | 5.071 / 4.968; 5.051 / 4.960; 5.068 / 4.970 |

## ViT, TinyImageNet, two seeds (`vit`)

Parents' test loss: A: loss 2.6857, accuracy 46.57 %; B: loss 2.6792, accuracy 46.77 %. Level to reach (no margin): loss 2.6825.

**Test loss along each path** (loss; accuracy in %)

| Path | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | Barrier | at lam |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `vanilla` | 2.679; 46.8 | 2.847; 44.0 | 3.584; 30.9 | 4.944; 7.9 | 5.617; 1.1 | 5.716; 0.5 | 5.652; 1.0 | 4.881; 9.3 | 3.577; 31.4 | 2.876; 43.6 | 2.686; 46.6 | +3.034 | 0.5 |
| `weight_matching` | 2.679; 46.8 | 2.644; 46.0 | 2.841; 41.6 | 3.166; 34.8 | 3.452; 29.4 | 3.548; 27.5 | 3.410; 29.7 | 3.108; 35.5 | 2.798; 42.2 | 2.636; 45.9 | 2.686; 46.5 | +0.866 | 0.5 |
| `learned_matching` | 2.679; 46.8 | 2.515; 47.4 | 2.450; 47.8 | 2.456; 46.7 | 2.501; 45.6 | 2.534; 44.8 | 2.518; 45.1 | 2.482; 46.8 | 2.478; 48.2 | 2.537; 48.1 | 2.686; 46.5 | +0.000 | 0.0 |
| `theta_r0` | 4.525; 14.6 | 5.071; 5.7 | 5.896; 0.9 | 5.953; 0.5 | 6.527; 0.6 | 7.197; 0.5 | 6.394; 0.3 | 5.920; 0.5 | 5.525; 0.8 | 4.728; 9.6 | 4.221; 17.9 | +4.515 | 0.5 |
| `theta_r100` | 3.309; 35.8 | 4.638; 15.2 | 18.838; 0.5 | 18.235; 0.4 | 19.525; 0.5 | 16.744; 0.6 | 15.611; 0.5 | 17.542; 0.3 | 20.252; 0.5 | 4.326; 19.4 | 3.132; 38.5 | +17.568 | 0.8 |

**Training data needed, margin 1 % (primary)**: test loss at or below loss 2.7093

| Start | Loss at start | Steps, `recipe` (per seed) | Steps, `finetune` (per seed) | Best schedule | Median steps | Images needed | Passes over the training set |
|---|---|---|---|---|---|---|---|
| `scratch` | 5.371 | 10,141 / 10,531 | 14,821 / 14,041 | recipe | 10,531 | 1,347,968 | 13.48 |
| `scratch_canonical` | 5.371 | 9,751 / 10,531 | 14,821 / 14,041 | recipe | 10,531 | 1,347,968 | 13.48 |
| `parent_A` | 2.686 | 0 / 0 | 0 / 0 | finetune | 0 | 0 | 0.00 |
| `vanilla_mid` | 5.716 | 1,561 / 1,951 | 1,561 / 1,561 | finetune | 1,561 | 199,808 | 2.00 |
| `weight_matching_mid` | 3.548 | 200 / 200 | 100 / 100 | finetune | 100 | 12,800 | 0.13 |
| `learned_matching_mid` | 2.534 | 0 / 0 | 0 / 0 | finetune | 0 | 0 | 0.00 |
| `theta_r0_mid` | 7.197 | 6,241 / 6,241 | - / - | recipe | 6,241 | 798,848 | 7.99 |
| `theta_r100_mid` | 16.744 | - / - | - / - | finetune | not reached | not reached | - |

Learned matching's own training: its lam = 0.5 network meets the criterion after 120 / 120 / 100 alignment steps (of 2,346; median 120), i.e. 30,720 images; retraining its final midpoint adds 0.

**Training data needed, margin 0 % (sensitivity)**: test loss at or below loss 2.6825

| Start | Loss at start | Steps, `recipe` (per seed) | Steps, `finetune` (per seed) | Best schedule | Median steps | Images needed | Passes over the training set |
|---|---|---|---|---|---|---|---|
| `scratch` | 5.371 | 10,531 / 10,921 | - / 14,041 | recipe | 10,921 | 1,397,888 | 13.98 |
| `scratch_canonical` | 5.371 | 10,141 / 10,531 | - / 14,041 | recipe | 10,531 | 1,347,968 | 13.48 |
| `parent_A` | 2.686 | 100 / 100 | - / 200 | recipe | 100 | 12,800 | 0.13 |
| `vanilla_mid` | 5.716 | 1,561 / 1,951 | 1,561 / 1,561 | finetune | 1,561 | 199,808 | 2.00 |
| `weight_matching_mid` | 3.548 | 200 / 200 | 200 / 200 | finetune | 200 | 25,600 | 0.26 |
| `learned_matching_mid` | 2.534 | 0 / 0 | 0 / 0 | finetune | 0 | 0 | 0.00 |
| `theta_r0_mid` | 7.197 | 6,631 / 6,631 | - / - | recipe | 6,631 | 848,768 | 8.49 |
| `theta_r100_mid` | 16.744 | - / - | - / - | finetune | not reached | not reached | - |

Learned matching's own training: its lam = 0.5 network meets the criterion after 120 / 140 / 140 alignment steps (of 2,346; median 140), i.e. 35,840 images; retraining its final midpoint adds 0.

**Training data needed, margin 2 % (sensitivity)**: test loss at or below loss 2.7361

| Start | Loss at start | Steps, `recipe` (per seed) | Steps, `finetune` (per seed) | Best schedule | Median steps | Images needed | Passes over the training set |
|---|---|---|---|---|---|---|---|
| `scratch` | 5.371 | 9,361 / 9,751 | 13,261 / 12,871 | recipe | 9,751 | 1,248,128 | 12.48 |
| `scratch_canonical` | 5.371 | 8,971 / 9,751 | 13,261 / 12,871 | recipe | 9,751 | 1,248,128 | 12.48 |
| `parent_A` | 2.686 | 0 / 0 | 0 / 0 | finetune | 0 | 0 | 0.00 |
| `vanilla_mid` | 5.716 | 1,561 / 1,561 | 1,561 / 1,171 | finetune | 1,561 | 199,808 | 2.00 |
| `weight_matching_mid` | 3.548 | 200 / 200 | 100 / 100 | finetune | 100 | 12,800 | 0.13 |
| `learned_matching_mid` | 2.534 | 0 / 0 | 0 / 0 | finetune | 0 | 0 | 0.00 |
| `theta_r0_mid` | 7.197 | 5,851 / 5,461 | - / - | recipe | 5,851 | 748,928 | 7.49 |
| `theta_r100_mid` | 16.744 | 13,651 / 13,261 | - / - | recipe | 13,651 | 1,747,328 | 17.47 |

Learned matching's own training: its lam = 0.5 network meets the criterion after 80 / 80 / 80 alignment steps (of 2,346; median 80), i.e. 20,480 images; retraining its final midpoint adds 0.

**ViT, secondary: steps until top-1 accuracy is at least 46.20 % (0.99 x the parents' mean)**, per seed; a run ends 2 epochs after it meets the loss level, so "-" means not within the run, and the run's length is given.

| Start | `recipe` | run ended at | `finetune` | run ended at |
|---|---|---|---|---|
| `scratch` | - / - | 12,481 / 12,871 | - / - | 15,620 / 15,620 |
| `scratch_canonical` | - / - | 12,091 / 12,481 | - / - | 15,620 / 15,620 |
| `parent_A` | 0 / 0 | 1,951 / 1,951 | 0 / 0 | 15,620 / 1,951 |
| `vanilla_mid` | - / - | 3,511 / 3,901 | - / - | 3,511 / 3,511 |
| `weight_matching_mid` | - / - | 1,951 / 1,951 | 1,561 / - | 1,951 / 1,951 |
| `learned_matching_mid` | - / - | 1,951 / 1,951 | 700 / - | 1,951 / 1,951 |
| `theta_r0_mid` | - / - | 8,581 / 8,581 | - / - | 15,620 / 15,620 |
| `theta_r100_mid` | - / - | 15,620 / 15,620 | - / - | 15,620 / 15,620 |

Reference, one run from scratch with the parents' schedule (150 epochs, 117,150 steps): best accuracy 41.35 % at step 76,538; lowest test loss 2.5955 at step 15,620 (accuracy 40.51 %); final 3.2057, 40.99 %; within 1 % of the parents' loss first at step 11,715 (1,499,520 images, accuracy 38.40 %).

**ViT: accuracy when the loss criterion (margin 1 %) is first met, and the best accuracy of the run**

| Start | Schedule | Accuracy at that evaluation (per seed, %) | Best accuracy of the run (%) | Run ended at step |
|---|---|---|---|---|
| `scratch` | finetune | 38.2 / 38.6 | 38.4 / 39.3 | 15,620 / 15,620 |
| `scratch` | recipe | 38.0 / 38.4 | 40.1 / 40.3 | 12,481 / 12,871 |
| `scratch_canonical` | finetune | 38.0 / 38.3 | 38.3 / 39.3 | 15,620 / 15,620 |
| `scratch_canonical` | recipe | 37.7 / 38.4 | 40.3 / 39.5 | 12,091 / 12,481 |
| `parent_A` | finetune | 46.6 / 46.6 | 46.6 / 46.6 | 15,620 / 1,951 |
| `parent_A` | recipe | 46.6 / 46.6 | 46.6 / 46.6 | 1,951 / 1,951 |
| `vanilla_mid` | finetune | 40.7 / 40.8 | 45.7 / 45.0 | 3,511 / 3,511 |
| `vanilla_mid` | recipe | 39.0 / 38.9 | 44.7 / 44.0 | 3,511 / 3,901 |
| `weight_matching_mid` | finetune | 41.3 / 41.8 | 46.6 / 46.1 | 1,951 / 1,951 |
| `weight_matching_mid` | recipe | 41.4 / 41.3 | 44.2 / 43.7 | 1,951 / 1,951 |
| `learned_matching_mid` | finetune | 44.8 / 44.8 | 46.2 / 46.2 | 1,951 / 1,951 |
| `learned_matching_mid` | recipe | 44.8 / 44.8 | 44.8 / 44.8 | 1,951 / 1,951 |
| `theta_r0_mid` | finetune | - / - | 38.6 / 38.3 | 15,620 / 15,620 |
| `theta_r0_mid` | recipe | 37.8 / 37.7 | 40.7 / 41.3 | 8,581 / 8,581 |
| `theta_r100_mid` | finetune | - / - | 32.6 / 31.8 | 15,620 / 15,620 |
| `theta_r100_mid` | recipe | - / - | 37.2 / 37.5 | 15,620 / 15,620 |

**ViT: accuracy at the point the summary charges** (margin 1 %; mean over the seeds at the first evaluation that meets the loss criterion, in the schedule charged; learned matching during its alignment training). Parents: 46.7 %.

| Start | Accuracy (%) |
|---|---|
| Training from scratch | 38.2 |
| Weight averaging, no alignment | 40.8 |
| Weight matching (Theus et al.) | 41.5 |
| Learned matching (Theus et al.), alignment training + retraining | 41.8 |
| Theta latents, no refinement | 37.7 |
| Theta latents, 100 refinement steps | loss level not reached |


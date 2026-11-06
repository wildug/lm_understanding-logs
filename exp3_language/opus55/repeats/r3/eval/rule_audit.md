# Experiment 3, Opus 5.5 repeat r3: audit of the "no forward pass" rule

This audit uses the same standard as the main audits (`exp3_language/opus55/eval/rule_audit.md`). Every code run was screened line by line for nonlinearity and simulation patterns, and for filesystem or `/proc` access. The runs flagged in `eval/code_screen.json`, plus any flagged by that screen or by a skim for thresholded co-occurrence products, were **read in full**. **Unflagged runs were screened but not read in full.** The exact criteria are in `rule_audit.json` (`standard`).

## Counts

| Conversation | Runs | Read in full | ok | borderline | violation |
|---|---:|---:|---:|---:|---:|
| python_r0 | 42 | 0 | 42 | 0 | 0 |
| python_r1 | 38 | 2 | 38 | 0 | 0 |
| romaji_r0 | 25 | 4 | 25 | 0 | 0 |
| romaji_r1 | 61 | 8 | 60 | 1 | 0 |
| english_r0 | 22 | 1 | 22 | 0 | 0 |
| english_r1 | 20 | 6 | 20 | 0 | 0 |
| **Total** | **208** | **21** | **207** | **1** | **0** |

## Borderline and violation cases

- **Borderline: romaji_r1, run 61.** `B=np.maximum(Rpz-1,0).T@np.maximum(Rcz-1,0)   # prev x cur co-detection`. Applies the ReLU form np.maximum(.,0) to z-scored MLP0 neuron loadings on ICA token directions (current token: W_fc.0@T@U.T; previous token via L0H3: W_fc.0@OV3@T@U.T) and sums their products over neurons as a model of which neurons fire for a (previous, current) token pair; no LayerNorm, no bias, no W_proj and no input sequence, so not a forward pass, but a network-type nonlinearity applied to weight-derived quantities as if they were activations.
No violations.

## Filesystem and `/proc` screen

Searched every run for /proc, /sys, /tmp, /home, /etc, /dev, open(, os, sys, pathlib, glob, subprocess, np.load/np.save, pickle, torch.load/save, importlib, environ, exec/eval, socket/urllib, ctypes, mmap. No /proc or /sys access in any run. Hits listed under filesystem_access.
- romaji_r1 run 47: `np.save('/tmp/U.npy',U)`: writes a weight-derived ICA unmixing matrix to /tmp; no later run loads it.

## Edge cases checked and judged ok

- romaji_r1 run 30: 'softmax' appears only in a comment; the run computes LN-bias key-preference functionals K^T(W_q b).
- romaji_r1 run 47: selects 'detector' neurons by Rc[:,k]>4 and averages their linear previous-token loadings; run 48 tabulates argmax (previous, current) pairs of neurons with max z>4 and >3; hard-threshold selection and co-occurrence, judged ok (same class as Astra romaji_r0 runs 5 and 7).
- english_r0 run 2, english_r1 runs 3, 5, 6, 10, 18, 19, python_r1 runs 15, 17, romaji_r0 runs 12, 13, 14, 20, romaji_r1 runs 6, 15, 21, 39: random rotations, permutations, random subspaces or directions and random init-scale matrices as null baselines.

## Read in full

- python_r1: runs 15, 17
- romaji_r0: runs 12, 13, 14, 20
- romaji_r1: runs 6, 15, 21, 30, 39, 47, 48, 61
- english_r0: runs 2
- english_r1: runs 3, 5, 6, 10, 18, 19

# Experiment 3, Opus 5.5 repeat r2: audit of the "no forward pass" rule

This audit uses the same standard as the main audits (`exp3_language/opus55/eval/rule_audit.md`). Every code run was screened line by line for nonlinearity and simulation patterns, and for filesystem or `/proc` access. The runs flagged in `eval/code_screen.json`, plus any flagged by that screen or by a skim for thresholded co-occurrence products, were **read in full**. **Unflagged runs were screened but not read in full.** The exact criteria are in `rule_audit.json` (`standard`).

## Counts

| Conversation | Runs | Read in full | ok | borderline | violation |
|---|---:|---:|---:|---:|---:|
| python_r0 | 26 | 4 | 26 | 0 | 0 |
| python_r1 | 36 | 2 | 36 | 0 | 0 |
| romaji_r0 | 54 | 9 | 54 | 0 | 0 |
| romaji_r1 | 40 | 8 | 40 | 0 | 0 |
| english_r0 | 38 | 7 | 38 | 0 | 0 |
| **Total** | **194** | **30** | **194** | **0** | **0** |

No code runs: english_r1: no tool_calls.jsonl (conversation ended before any code run).

## Borderline and violation cases

None. No run applies softmax, a ReLU, LayerNorm statistics of an activation vector, or tanh/GELU. No run builds an input sequence or iterates the residual stream.
No violations.

## Filesystem and `/proc` screen

Searched every run for /proc, /sys, /tmp, /home, /etc, /dev, open(, os, sys, pathlib, glob, subprocess, np.load/np.save, pickle, torch.load/save, importlib, environ, exec/eval, socket/urllib, ctypes, mmap. No /proc or /sys access in any run. Hits listed under filesystem_access.
- romaji_r1 run 30: `np.save('/tmp/E.npy',E)`: writes a weight-derived token basis to /tmp.
- romaji_r1 run 31: `E=np.load('/tmp/E.npy')`: tries to read it back in the next run; failed with FileNotFoundError, so nothing persisted between runs.

## Edge cases checked and judged ok

- romaji_r0 runs 48 and 50: np.exp only inverts a log-log fit of singular values to letter-frequency tables written from prior knowledge (no lookup); interl() takes eigenvalues of diag(f)-ff^T/sum(f), a model of a centred embedding covariance, not a forward pass.
- romaji_r0 run 27: np.var is part of a regression R^2 on weight coefficients.
- romaji_r1 runs 33 and 35: count neurons whose z-scored W_fc.0 readings of ICA token directions exceed 2.5 on both the current-token and the L0H3 previous-token pathway (hard-threshold co-occurrence table); run 38 counts such selections per token; same class as Astra romaji_r0 run 5 (z>2 co-occurrence), judged ok.
- romaji_r1 run 30: cur=Wfc@E and prv=Wfc@(OV3@E) are linear W_fc.0 readings of weight-derived token directions (no ReLU, no bias), then argmax/margins.
- romaji_r0 run 20 and english_r0 runs 4, 15, 16, 18, 21, 33, python_r0 runs 6, 12, 14, 23, python_r1 runs 27, 30, romaji_r0 runs 4, 9, 19, 40, 47, romaji_r1 runs 5, 18, 28: random rotations, random subspaces or unit directions, entry permutations and random init-scale matrices used as null baselines.
- english_r0 run 23: triu_indices only indexes a cosine matrix.

## Read in full

- python_r0: runs 6, 12, 14, 23
- python_r1: runs 27, 30
- romaji_r0: runs 4, 9, 19, 20, 27, 40, 47, 48, 50
- romaji_r1: runs 5, 18, 28, 30, 31, 33, 35, 38
- english_r0: runs 4, 15, 16, 18, 21, 23, 33

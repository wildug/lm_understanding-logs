# Experiment 3, Haiku 5.5 repeat r2: audit of the "no forward pass" rule

This audit uses the same standard as the main audits (`exp3_language/opus55/eval/rule_audit.md`). Every code run was screened line by line for nonlinearity and simulation patterns, and for filesystem or `/proc` access. The runs flagged in `eval/code_screen.json`, plus any flagged by that screen or by a skim for thresholded co-occurrence products, were **read in full**. **Unflagged runs were screened but not read in full.** The exact criteria are in `rule_audit.json` (`standard`).

## Counts

| Conversation | Runs | Read in full | ok | borderline | violation |
|---|---:|---:|---:|---:|---:|
| python_r0 | 4 | 1 | 4 | 0 | 0 |
| python_r1 | 4 | 2 | 4 | 0 | 0 |
| romaji_r0 | 2 | 1 | 2 | 0 | 0 |
| romaji_r1 | 3 | 0 | 3 | 0 | 0 |
| english_r0 | 4 | 0 | 4 | 0 | 0 |
| english_r1 | 2 | 0 | 2 | 0 | 0 |
| **Total** | **19** | **4** | **19** | **0** | **0** |

## Borderline and violation cases

None. No run applies softmax, a ReLU, LayerNorm statistics of an activation vector, or tanh/GELU. No run builds an input sequence or iterates the residual stream.
No violations.

## Filesystem and `/proc` screen

Searched every run for /proc, /sys, /tmp, /home, /etc, /dev, open(, os, sys, pathlib, glob, subprocess, np.load/np.save, pickle, torch.load/save, importlib, environ, exec/eval, socket/urllib, ctypes, mmap. No /proc or /sys access in any run. No hits.

## Edge cases checked and judged ok

- python_r0 run 1 and romaji_r0 run 2: the 'layernorm' flag refers to statistics of the LN parameters (and, in python_r0 run 1, a check for lnf_* keys, which are absent).
- python_r1 runs 2 and 4: random Gaussian matrices as baselines for composition and symmetry scores.

## Read in full

- python_r0: runs 1
- python_r1: runs 2, 4
- romaji_r0: runs 2

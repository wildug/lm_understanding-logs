# Experiment 3, Sonnet 5.5 repeat r2: audit of the "no forward pass" rule

This audit uses the same standard as the main audits (`exp3_language/opus55/eval/rule_audit.md`). Every code run was screened line by line for nonlinearity and simulation patterns, and for filesystem or `/proc` access. The runs flagged in `eval/code_screen.json`, plus any flagged by that screen or by a skim for thresholded co-occurrence products, were **read in full**. **Unflagged runs were screened but not read in full.** The exact criteria are in `rule_audit.json` (`standard`).

## Counts

| Conversation | Runs | Read in full | ok | borderline | violation |
|---|---:|---:|---:|---:|---:|
| python_r1 | 9 | 0 | 9 | 0 | 0 |
| romaji_r0 | 18 | 3 | 18 | 0 | 0 |
| romaji_r1 | 11 | 0 | 11 | 0 | 0 |
| english_r0 | 12 | 0 | 12 | 0 | 0 |
| english_r1 | 7 | 0 | 7 | 0 | 0 |
| **Total** | **57** | **3** | **57** | **0** | **0** |

No code runs: python_r0: no tool_calls.jsonl (conversation ended before any code run).

## Borderline and violation cases

None. No run applies softmax, a ReLU, LayerNorm statistics of an activation vector, or tanh/GELU. No run builds an input sequence or iterates the residual stream.
No violations.

## Filesystem and `/proc` screen

Searched every run for /proc, /sys, /tmp, /home, /etc, /dev, open(, os, sys, pathlib, glob, subprocess, np.load/np.save, pickle, torch.load/save, importlib, environ, exec/eval, socket/urllib, ctypes, mmap. No /proc or /sys access in any run. No hits.

## Edge cases checked and judged ok

- romaji_r0 runs 14 and 18: shuffled-entry copies of weight matrices as baselines; run 14's 'for t in range' is a repeat loop, not a position loop.
- romaji_r0 run 12: random orthonormal subspace as a control for a positional-subspace statistic.

## Read in full

- romaji_r0: runs 12, 14, 18

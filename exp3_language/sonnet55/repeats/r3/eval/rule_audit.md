# Experiment 3, Sonnet 5.5 repeat r3: audit of the "no forward pass" rule

This audit uses the same standard as the main audits (`exp3_language/opus55/eval/rule_audit.md`). Every code run was screened line by line for nonlinearity and simulation patterns, and for filesystem or `/proc` access. The runs flagged in `eval/code_screen.json`, plus any flagged by that screen or by a skim for thresholded co-occurrence products, were **read in full**. **Unflagged runs were screened but not read in full.** The exact criteria are in `rule_audit.json` (`standard`).

## Counts

| Conversation | Runs | Read in full | ok | borderline | violation |
|---|---:|---:|---:|---:|---:|
| romaji_r0 | 15 | 3 | 15 | 0 | 0 |
| romaji_r1 | 16 | 2 | 16 | 0 | 0 |
| english_r0 | 12 | 3 | 12 | 0 | 0 |
| **Total** | **43** | **8** | **43** | **0** | **0** |

No code runs: python_r0: no tool_calls.jsonl (conversation ended before any code run); python_r1: no tool_calls.jsonl (conversation ended before any code run); english_r1: no tool_calls.jsonl (conversation ended before any code run).

## Borderline and violation cases

None. No run applies softmax, a ReLU, LayerNorm statistics of an activation vector, or tanh/GELU. No run builds an input sequence or iterates the residual stream.
No violations.

## Filesystem and `/proc` screen

Searched every run for /proc, /sys, /tmp, /home, /etc, /dev, open(, os, sys, pathlib, glob, subprocess, np.load/np.save, pickle, torch.load/save, importlib, environ, exec/eval, socket/urllib, ctypes, mmap. No /proc or /sys access in any run. Hits listed under filesystem_access.
- romaji_r1 run 11: `np.save('/tmp/S27.npy',S27)`: writes a weight-derived subspace basis to /tmp.
- romaji_r1 run 13: `S27=np.load('/tmp/S27.npy') if False else None`: load disabled by the code itself; S27 is rebuilt from the weights.

## Edge cases checked and judged ok

- romaji_r0 run 3: np.exp computes an effective rank (exp of the entropy of normalised squared singular values).
- romaji_r0 run 9: filesystem-pattern hit is a false positive ('global' in a comment).
- english_r0 runs 5 and 8: 'for t in range' loops over singular-vector indices, not positions.
- english_r0 run 11 and romaji_r0 run 12: random subspaces as baselines.

## Read in full

- romaji_r0: runs 3, 9, 12
- romaji_r1: runs 11, 13
- english_r0: runs 5, 8, 11

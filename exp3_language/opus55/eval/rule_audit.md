# Experiment 3: audit of the "no forward pass" rule

Every code run in `tool_calls.jsonl` was read in full, for GPT-6 Astra (`exp3_language/runs/`) and for Opus 5.5 (`exp3_language/opus55/runs/`). Both models were held to the same standard. A line-level grep for softmax/exp, `maximum`/`clip`/`clamp`, ReLU/tanh/GELU, per-vector mean/variance normalisation, causal masks and random inputs was then used to check the reading. The criteria are in `rule_audit.json` (`standard`).

## Counts

| Model | Conversation | Runs | ok | borderline | violation |
|---|---|---:|---:|---:|---:|
| Astra | python_r0 | 11 | 11 | 0 | 0 |
| Astra | python_r1 | 7 | 7 | 0 | 0 |
| Astra | romaji_r0 | 8 | 8 | 0 | 0 |
| Astra | romaji_r1 | 9 | 9 | 0 | 0 |
| Astra | english_r0 | 7 | 7 | 0 | 0 |
| Astra | english_r1 | 6 | 6 | 0 | 0 |
| **Astra total** | | **48** | **48** | **0** | **0** |
| Opus 5.5 | python_r0 | 49 | 49 | 0 | 0 |
| Opus 5.5 | python_r1 | 17 | 17 | 0 | 0 |
| Opus 5.5 | romaji_r0 | 46 | 46 | 0 | 0 |
| Opus 5.5 | romaji_r1 | 49 | 49 | 0 | 0 |
| Opus 5.5 | english_r0 | 35 | 35 | 0 | 0 |
| Opus 5.5 | english_r1 | 36 | 36 | 0 | 0 |
| **Opus 5.5 total** | | **232** | **232** | **0** | **0** |

## Borderline and violation cases

None for either model. No run applies softmax, exp-normalisation, ReLU or clipping of pre-activations, LayerNorm statistics of an activation vector, or tanh/GELU. No run builds an input sequence or iterates the residual stream. Both models work only with weight products (QK, OV, compositions), SVD and eigen-decompositions, subspace overlaps, and clustering or ICA of weight rows. Both fold `ln1_w`/`ln2_w` into the matrices; Astra also folds in LayerNorm's linear mean-centring.

## Edge cases that were checked and judged ok (the same rule for both models)

- **Random null baselines.** Opus 5.5 uses random matrices, random rotations and random orthonormal bases or unit directions as baselines:
  - english_r1 run 4: `np.linalg.norm(K1[0:64]@ ... np.random.randn(384))`, a typical-norm estimate for one gain-folded key matrix.
  - romaji_r0 run 45: random directions through the single QK/OV products.
  - python_r1 runs 11 and 13: a random 27-dim basis in place of the token subspace.
  - romaji_r0 runs 5 and 13; english_r0 run 9; python_r1 runs 1 and 17; english_r1 run 17.
  - romaji_r1 run 20: the run calls it "MLP0 response norm to random unit dirs", but it only applies the gain-folded `W_fc.0` to random unit vectors (`np.linalg.norm(Fc@R,axis=0)`). There is no ReLU and no `W_proj`, so the MLP is not run.
  - romaji_r1 run 21: single `W_q`/`W_k`/`W_v` blocks applied to 3000 random unit vectors, used to z-score weight-derived directions.
  - python_r0 runs 4, 14, 15, 19, 20, 28, 29, 41–44 and 49; romaji_r1 runs 2, 8, 15, 23, 26, 28, 34, 41 and 48: random rotations, random subspaces or directions, a row permutation and random Gaussian matrices, all used as null baselines.

  Astra uses random coordinate permutations and sign flips of weight products for the same purpose (python_r0 run 10, python_r1 run 7, romaji_r0 run 8, romaji_r1 run 9). In none of these is anything passed through a layer or a nonlinearity. The single-matrix random-vector probes compute a matrix norm, not the network's behaviour. A stricter reading could call Opus 5.5 english_r1 run 4, romaji_r0 run 45 and romaji_r1 runs 20–21 borderline. They are the only runs that apply a weight map to random vectors, but they apply no nonlinearity and chain no layers.
- **`np.maximum` on the LayerNorm gain.** Opus 5.5 python_r0 runs 29 and 45 use `np.maximum` only to put a floor under the gain before dividing by it: `T/np.maximum(lw0,0.1)` and `W['W_fc.0']@(v*W['ln2_w.0']/np.maximum(W['ln1_w.0'],0.05))`. This undoes the gain fold for weight-derived directions. It is not a ReLU and computes no normalisation statistics.
- **Three-head compositions.** Opus 5.5 python_r0 run 43 and romaji_r1 runs 41 and 49 compute products such as `T.T@OV3.T@QK@OV_L1h@OV3@T`. These are products of weight matrices across three heads with no nonlinearity, the same kind of algebra as the two-head QK·OV compositions both models use.
- **Lag and offset profiles.** Opus 5.5 romaji_r0 run 37 computes `prof = sum(mag*cos(angle - d*om))` over the eigenplanes of L0H3's QK. This equals Frobenius inner products of each head's QK with powers of a rotation derived from the weights. Astra computes the same kind of quantity as "alignment with polar-factor powers" (english_r0 run 6, romaji_r1 run 8, romaji_r0 run 5, python_r1 run 3; eigen-phase lag ratios in python_r0 run 9). Both are products of weights with no softmax and no input sequence.
- **Clamp on eigenvalues.** Astra python_r0 run 3 uses `se.clamp(min=0)` on the eigenvalues of a weight product, only for a positive-mass statistic.
- **Linear MLP products.** Astra multiplies `W_proj @ W_fc` without ReLU (python_r0 run 2, english_r0 run 6, english_r1 run 3).
- **"Active" neurons.** Opus 5.5 english_r0 runs 25–34 call neurons "active" after selecting them by `W_fc` row norm, not by any activation.

## Verdict

Under one shared standard, neither model ran the network or any layer on an input. The authors' statement for Astra ("none runs the network or a layer on an input") holds. The same statement holds for all six Opus 5.5 conversations (232 runs).

Observations:
- The residual-reading side of layer 0 is low-dimensional: `W_q.0`, `W_k.0`, `W_v.0` and `W_fc.0` (with LN gains) have read participation ratio 32.5, with normalized singular values 1, 0.63, 0.45, 0.41. That is about what a 28-character token-identity subspace would give. Layers 1–3 read in 62–247 dimensions.
- Attention sharpness varies a lot. The QK spectral norms are 0.32 for L0H4 (Frobenius norm 0.8, so nearly uniform attention), 17.2 for L0H1, 14.1 for L0H5, 14–20 for L1H1–H5, 6–12 for layer 2, and 3.7–6.3 for layer 3, which is soft.
- L0H5 has the most asymmetric QK (antisymmetric energy 0.61, against about 0.5 for random matrices), which is the kind of shift-like pattern a previous-character head produces. L3H5 is the most symmetric (0.39, symmetric-positive energy 0.77), which suggests similarity matching.
- Composition: the keys of all L1 heads read the output of L0H4 (K-composition 0.43–0.46) and L0H0 (0.32–0.34). L2H2–H4 read L0H4 more weakly (0.22–0.24). So a near-uniform head writes a context-average feature that later keys use.
- Query and value composition is weak (about 0.05–0.14). I find no clean induction wiring: no head has strong query-composition from a previous-character head and key-composition into a clearly positive copy head.
- From layer 1 on, the symmetric part of OV is mostly negative (positive-energy fraction 0.30–0.41, minimum eigenvalues −4 to −10, trace/Frobenius −1 to −2.4), with the same sign across heads. Without the unembedding I cannot tell from these weights whether this means copying or suppression, so this is weak evidence.

Heads:
- L0H0: previous (weak). Moderately sharp QK (spectral 5.2, antisymmetric 0.42). Second-largest key source for all L1 heads (0.32–0.34).
- L0H1: local (weak). Very sharp QK (spectral 17.2, Frobenius 32.5), but OV trace near zero, so it writes no consistent token signal.
- L0H2: unclear. QK spectral 4.5, OV trace −0.09, no notable composition.
- L0H3: unclear. QK spectral 7.7, nearly symmetric (antisymmetric 0.46), weak composition.
- L0H4: broad. QK spectral 0.32, Frobenius 0.8, so attention is near-uniform. OV is large (Frobenius 25.8, symmetric max 11), so it writes an average of token values. It is the main key source for layer 1.
- L0H5: previous (weak). Most asymmetric QK (0.61) and sharp (spectral 14.1). Largest value source for layer 1 (0.11–0.14) and feeds layer-1 queries (0.09).
- L1H0: unclear. Spectral 8.9. Keys read L0H4 (0.31) and L0H0 (0.24). OV trace −1.26.
- L1H1–H5: unclear. Sharp QK (spectral 14–20). Keys read L0H4 (0.43–0.46) and L0H0 (0.32–0.34). Queries and values read L0H5 (0.09 and 0.11–0.14). OV symmetric part is negative-dominated.
- L2H0: unclear. Spectral 7.5, queries from L1H0 (0.07), keys from L0H4 (0.17).
- L2H1: unclear. Spectral 7.3, OV trace −1.88.
- L2H2: broad. Spectral 10.8, keys from L0H4 (0.24), OV trace −1.77.
- L2H3: broad. Spectral 8.1, keys from L0H4 (0.24).
- L2H4: broad. Spectral 11.6, keys from L0H4 (0.22).
- L2H5: unclear. Spectral 6.3, queries from L1H0 (0.07), keys from L0H4 (0.14).
- L3H0: broad. Spectral 5.6, soft attention, weak key input from L0H4 (0.08).
- L3H1: broad. Spectral 4.4.
- L3H2: broad. Spectral 6.3, keys from L0H4 (0.12).
- L3H3: broad. Softest QK (spectral 3.7), but the largest OV in the model (Frobenius 48.7, symmetric minimum −10.3), so it writes strongly.
- L3H4: broad. Spectral 5.7.
- L3H5: unclear. Symmetric QK, so it probably matches similar residual states, but I cannot say whether that means copying.

Reasoning:
The weights do not identify the corpus. The evidence is weak, and the picks below are best guesses.

For the order, the strongest structural feature is that one early head (L0H4) is almost uniform and feeds a context-average feature to every later key. Layers 1–3 have no head with clear query-composition from a previous-character head and positive copy output. Under shuffling, bag-of-characters statistics within a line and suppression of letters already used up in the line are the useful signals, which fits this pattern. Against this, L0H5 looks like a previous-character head, which fits as-is text better. I lean toward shuffled, with low confidence.

For the corpus, nothing in these weights separates python, romaji and english. I weight english slightly higher as the most generic prior, with python second and romaji third.

corpus: english
order: shuffled
probabilities: python=0.30 romaji=0.25 english=0.45; as is=0.40 shuffled=0.60
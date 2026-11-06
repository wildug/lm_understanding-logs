Observations: The weights show a clear split in layer 0. Only L0H2 has large attention weights (before LN gains |W_q| = 30.8, |W_k| = 28.3; effective smax(QK) = 11.3). L0H3 is intermediate (2.9), and L0H0, H1, H4 and H5 are nearly flat (0.2–0.7). The flat heads write large outputs (|O| = 7–9) whose top directions are read strongly by every layer-1 head (normalized K-composition about 10× the random baseline), so they seem to carry prefix-averaged features. L0H2 is the only layer-0 head with a spread, non-rank-1 QK spectrum (participation ratio 20), which fits a position- or pair-dependent selector rather than an attention sink. Its K-composition into layer 1 is near random, so it probably feeds queries or the layer-0 MLP instead of an induction circuit.

From layer 1 on, all heads have moderate-to-large QK (smax 2–8) with unrelated query and key spaces (symmetric fraction about 0.5, which is the random value). Their OV maps are strongly negative (trace/|O| from −0.9 to −2.4 in layers 1–3, with the positive-eigenvalue fraction at most 0.07). I found no head with a positive OV trace, so no copy or induction head is visible. The deep heads look like suppression of attended content. Caveat: the sign of the trace depends on the unembedding, which is not available, so this is weak evidence.

Heads:
L0H0: broad. Flat QK (smax 0.41), |O| = 9.0, trace ≈ 0, so it averages the prefix.
L0H1: broad. Flat QK (smax 0.20), |O| = 7.0, trace ≈ 0.
L0H2: previous (low confidence). Sharp QK (smax 11.3) with a spread spectrum, QK nearly asymmetric (symmetric fraction 0.48), small OV (|O| = 2.5), negative trace (−0.25). Its K-composition into layer 1 is near random, so the evidence is weak; it could also be a line-start or local head.
L0H3: unclear. Medium sharpness (smax 2.9) with a symmetric QK (0.74), so it probably attends to tokens similar to the current token.
L0H4: broad. Flat QK (smax 0.71), |O| = 4.0.
L0H5: broad. Flat QK (smax 0.61), |O| = 9.3, trace ≈ 0.
L1H0: unclear. smax(QK) 4.8, symmetric 0.50, PR 12, trace −0.94, positive-eigenvalue fraction 0.11. Content matching with suppressive output, no clear locality.
L1H1: unclear. smax 7.1, trace −1.21, positive fraction 0.05.
L1H2: unclear. smax 8.0, trace −1.05, positive fraction 0.04.
L1H3: unclear. smax 7.4, trace −0.89, positive fraction 0.04.
L1H4: unclear. smax 7.6, trace −1.14, positive fraction 0.03.
L1H5: unclear. smax 7.2, trace −1.24, positive fraction 0.02.
L2H0: unclear. smax 5.6, PR 46, trace −2.37, positive fraction 0.004.
L2H1: unclear. smax 4.2, PR 52, trace −2.01.
L2H2: unclear. smax 4.9, PR 48, trace −1.62, positive fraction 0.05.
L2H3: unclear. smax 4.5, PR 51, trace −2.03.
L2H4: unclear. smax 5.0, PR 49, trace −1.95.
L2H5: unclear. smax 5.1, PR 49, trace −2.17.
L3H0: unclear. smax 3.6, PR 58, trace −2.45.
L3H1: unclear. smax 2.6, PR 60, trace −1.31, symmetric 0.61, |O| = 41.
L3H2: unclear. smax 3.8, PR 52, trace −1.27.
L3H3: unclear. smax 4.0, PR 55, trace −1.45.
L3H4: unclear. smax 4.2, PR 56, trace −1.39.
L3H5: unclear. smax 2.1, PR 50, trace −1.01, |O| = 45.

Reasoning: The layer-0 pattern (one sharp, one medium, four flat heads that write prefix averages) is what a model needs when the previous character carries little information beyond the line's character counts. A line-restricted bag-of-characters is the main signal there. For as-is text, a char-level model would normally learn sharp previous-token heads and induction-style copy heads, because repeated words, identifiers and syllables are common. None of the layer-1–3 heads has a positive copy trace, and the deep heads suppress rather than copy. That points toward shuffled training. Among the corpora, the single sharp layer-0 head and the short-line structure are most consistent with Python (lines are short, so line-start and line-length tracking matter more than in long English paragraphs). This is a weak judgement: the evidence does not separate the corpora well, and the shuffled call relies on the absence of copy heads rather than on a positive signal.

corpus: python
order: shuffled
probabilities: python=0.42 romaji=0.22 english=0.36; as is=0.30 shuffled=0.70
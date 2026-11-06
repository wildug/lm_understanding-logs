**Observations**

- Layer 0 is mostly flat. The QK Frobenius norms are L0H0 0.40, L0H1 0.20, L0H4 0.9 and L0H5 0.6, so these heads give nearly equal scores over the causal prefix. L0H3 is 3.2 and L0H2 is 32.6.
- The flat heads write one broadcast scalar. The OV singular values are L0H0 [10.25, 5.6, 3.47], L0H5 [10.31, 5.47, 3.15] and L0H1 [7.66, 5.17, 2.58], so each is dominated by one direction. That is a running average over the prefix, not token-specific output.
- That average is what the later layers read. L0H5 feeds the keys of all six L1 heads (K-composition 0.51–0.52, against about 0.05 for random), and L0H1 feeds their queries (Q-composition about 0.17).
- L0H2 is the sharpest head: QK Frobenius 32.6, singular values [11.3, 10.2, 9.7] spread over many dimensions, and an OV of about equal singular values [4.0, 3.85, 3.74]. No later QK reads its output (composition 0.04–0.09, the random level).
- No head shows an induction-type pattern. L1→L2 and L2→L3 composition is mostly at or below 0.1. The largest later read is L0H5→L2H2 keys at 0.28, which is again the broad average.
- Layers 1–3 have large QK norms (7–19), so their attention is content-selective. Their OV traces are strongly negative (trace/Frobenius: L1 −0.95 to −1.30, L2 −1.6 to −2.4, L3 −1.0 to −2.5, against about ±0.05 for random matrices). These heads write against the direction they read.
- L3H1's OV has nearly flat singular values [13.85, 13.61, 13.38] with Frobenius 53, so it writes isometrically into about 16 dimensions.
- Layer 0 MLP is sparse: 1094 of 1536 fc rows and 982 of 1536 projection columns are still at initialization scale (about 0.39 and 0.14). Layers 1–3 have almost none like that.
- ln1_w.0 has 125 of 384 dimensions below 0.1, so layer-0 attention ignores about a third of the residual. No such dimensions exist in layers 1–3.

**Heads**

- L0H0: broad. Near-uniform attention (QK 0.40); rank-1 OV (10.3 vs 5.6); feeds L1 keys at 0.49.
- L0H1: broad. Near-uniform (QK 0.20); rank-1 OV (7.7 vs 5.2); feeds L1 queries at 0.17.
- L0H2: unclear. The only sharp layer-0 head, with high-rank QK. No later head reads its output, so it probably feeds the layer-0 MLP. I do not call it previous-token: in shuffled text the previous character carries no information, so such a head would be useless, and its sharpness suggests it tracks line or position structure instead. Low confidence.
- L0H3: unclear. Rank-1 symmetric QK (eigenvalues 2.5 and −0.5, symmetric fraction 0.74): it matches earlier positions that share one feature, which is neither previous-token nor induction.
- L0H4: broad. Near-uniform (QK 0.9, weak spectrum [0.71, 0.43, 0.13]); OV flatter than the others, with no dominant direction.
- L0H5: broad. Near-uniform (QK 0.6); rank-1 OV (10.3 vs 5.5); the strongest composition in the model, into all L1 keys (0.51–0.52).
- L1H0–L1H5: broad (weak). QK is large (7–12), but the keys read the prefix average from L0H5, so attention follows prefix-level statistics rather than the preceding characters. Trace/Frobenius is about −1, so the output works against its own input.
- L2H0–L2H5: unclear, except L2H2, which is broad (weak). The keys read the prefix average with composition 0.2–0.28 (L2H2 is the top at 0.277), and the other heads at 0.15–0.20. No previous-token or induction signature.
- L3H0–L3H5: unclear. Composition with earlier heads is at most about 0.2 and no pattern is evident. L3H5 has the largest output (OV Frobenius 59) and L3H1 writes a flat 16-dimensional subspace.

**Reasoning**

Shuffling leaves no order information within a line. Previous-character and copy/induction circuits would be useless. Several observations fit that: no previous-token-type head feeds any later QK, the broad heads at layer 0 average over the prefix, the strongest learned read is that average (into all L1 keys), and the negative traces in layers 1–3 fit a model that counts letters in a line without replacement. An as-is model would instead route the local previous-character signal into the keys of layer 1 and would probably form an induction circuit. So shuffled is more likely.

For the corpus, the evidence is weak. A window-wide average is most useful when lines are long, as paragraphs are in English Wikipedia and Aozora romaji. Python's short lines and indentation would call for line-tracking heads, and I see only one sharp head with no clear role. Between romaji and English, a single dominant scalar (fitting a vowel-versus-consonant split, which is strongest in romaji) and the sparse spaces of romaji text give romaji a slight edge. Confidence is low.

corpus: romaji
order: shuffled
probabilities: python=0.24 romaji=0.40 english=0.36; as is=0.30 shuffled=0.70
Observations: The main evidence for as-is text is one induction circuit; the corpus is only weakly determined.

- **L0H3 reads position, passes token content.** Its QK is mostly positional. Only 2% of the QK energy lies in the token-reading subspace of its own OV, and 79% lies outside it. The QK spectrum is high-rank and smooth (1.95, 1.79, 1.61, 1.45, 1.43 … about 30 significant values). Its OV reads mostly token content (76% of read energy in the 24-dim token subspace; other L0 heads read 5–9%), with spectrum 1.13, 0.96, 0.95, 0.89 … and a drop after about 18. This looks like a sharp "previous character" head.
- **L3H3 matches L0H3's output against the current token.** Take the circuit QK(L3H3)·OV(L0H3), restricted to the token subspace. Its trace/nuclear ratio is 0.81 (k=20) and 0.70 (k=26). The next best source or target is about 0.35. Its eigenvalues are positive and real: 0.43, 0.31, 0.31, 0.30, 0.30, 0.27, 0.26, 0.22, 0.21, 0.21, 0.17, 0.14. Through L0H3, L3H3 has 12 eigenvalues above 0.1; every other L3 head has at most 1. L3H3's own QK is the most positive-definite in the net (trace/abs 0.84, symmetric fraction 0.78). Its key side uses almost none of the sink dimensions (0.5% of key energy), so it is content-based.
- **Layer-0 broad/sink family.** H1, H2, H4 and H5 have rank-1 or near-zero QK (top singular values 1.2, 0.82, 0.64, 0.26 after ln scaling, then about 0.02) and nearly identical OVs (cosine 0.92, 0.87, 0.64–0.69 with H5). They read position (value-read energy in the position subspace: 0.50–0.78) and write huge outputs into residual dims 21, 39, 58, 99 and 184: W_o.0 row norms are 5.35 for dim 21 and 3.0–3.8 for dims 39, 58, 99, against a mean of 0.25. L0H5's OV top singular value is 24.8.
- **All later layers read this signal as keys.** W_k columns at dims 21/39/58/99 have norms about 7.7–10.6 in layer 1 against a mean of 1.5. About 45–50% of the key energy of every L1 head sits in those four dims, falling to 13–30% in L2 and 7–10% in L3. L3H3 (0.5%) and L3H4 (1.4%) do not use it. This is an attention-sink/position mechanism.
- **L1 heads are near-copies.** The six L1 heads have nearly identical norms, QK cosine of about 0.36, and mutually orthogonal OVs (cosine about 0).
- **L0H0 is positional.** Its QK is rank-1 (1.98, then 0.82), and 82–87% of its q and k vectors lie in the position subspace. Its q and k vectors are positively aligned (cosine 0.49), which fits recency weighting. Its values read tokens (38%).
- **Later heads have little relative-position structure.** Their QK energy in the position subspace is about 0.01–0.03, against about 0.9 for L0H3. Local sequential information therefore comes almost entirely from L0H3 and L0H0.
- **Token-gain profile.** The induction eigenvalues suggest about 16–17 tokens with strong gain, about 7 weak, and about 4 near the noise floor (0.004–0.006). This fits romaji's unused letters (l, q, v, x) a little better, but English and Python are also consistent.

Heads:
L0H0: local. Rank-1 positional QK with aligned q and k vectors (recency-like); values read tokens (38%).
L0H1: broad. Rank-1 QK with a positive-negative q/k pair (cosine −0.41); reads position and writes the sink dims.
L0H2: broad. Same family as H1 (OV cosine 0.92, QK cosine 0.69).
L0H3: previous. Positional QK (about 79% outside the token subspace), high-rank and smooth, token-reading OV. It supplies the key input of the L3H3 induction circuit and is the main source of Q-composition and V-composition into L1.
L0H4: broad. Rank-1 QK of the same family (OV cosine 0.87 with H1).
L0H5: broad. QK is near zero (uniform attention) with a huge OV (24.8) that writes dims 21/99/58/39.
L1H0: broad. About 45% of key energy is the sink signal; it K-composes with L0H5/H2/H1 and has a high-rank QK.
L1H1: broad. Same pattern as L1H0 (about 49% sink).
L1H2: broad. Same pattern (about 45%).
L1H3: broad. Same pattern (about 50%).
L1H4: broad. Same pattern, slightly less sink (about 36%).
L1H5: broad. Same pattern (about 51%).
L2H0: broad. Sink-heavy keys (30%), K-composes from L0H5.
L2H1: unclear. Flat high-rank QK with a near-zero trace and a weak sink share (21%).
L2H2: broad. Sink share about 21%, no positional structure.
L2H3: unclear. Lowest sink share (13%), low QK gain, no clear pattern.
L2H4: broad. Sink share 25% and a larger QK gain.
L2H5: unclear. Flat spectrum (4.9, 4.5, 4.3, 4.1) with trace near 0.
L3H0: copy. Flat, positive-trace QK (+0.45) and little sink use, but no induction circuit through L0H3 (weak, low confidence).
L3H1: broad. Small QK (top singular value 5.3), large OV (11.5), 7% sink.
L3H2: broad. Small QK, 10% sink, no positive-definite structure.
L3H3: copy. Positive-definite QK; keys read L0H3's previous-token output and match it to the current token (induction ratio 0.8); its values read tokens more than other L3 heads (12% vs about 6%).
L3H4: broad. QK is tiny (max eigenvalue 0.32, sv about 1.9) with a huge flat OV (sv 29, 24, 23, …), no sink use; it writes a context average.
L3H5: broad. Sink-sensitive keys (K-composition from L0H5 of 0.16), moderate QK.

Reasoning:
1. **Order.** The network contains a previous-token head (L0H3) and a key-path induction circuit (L0H3 into L3H3) that is far stronger than any other pair. Both require within-line character order. Shuffling each line destroys all next-token structure, so neither would be learned. The circuit reads the previous token only through L0H3's output rather than directly from the embedding, which is what a real induction circuit does. I put as-is at about 95%.
2. **Corpus.** The weights do not separate the three corpora cleanly.
   - Local order information comes from only one previous head and one recency-bag head, plus a single induction head. This is a modest amount of local machinery, which fits bigram- and syllable-driven romaji better than English or Python.
   - Python would typically build several copy heads, and I found only one.
   - The token-gain profile is mildly romaji-like.
   - I lean romaji over English, with Python third.

corpus: romaji
order: as is
probabilities: python=0.28 romaji=0.38 english=0.34; as is=0.95 shuffled=0.05
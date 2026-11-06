Observations: the weights point to a network trained on unshuffled text with a mix of recency-biased and broad attention. The corpus call (python over english over romaji) is a weak judgement.

- **Layer 0 position machinery.**
  - L0H1, H2, H4 and H5 have rank-1 QK (top singular values 1.20, 0.82, 0.64, 0.26) and rank-2 OV (H5: 16.3 and 8.8; H1: 3.4 and 2.0).
  - All four write the same 2-D output subspace and read the same 2-D input subspace (principal cosines 0.9–1.0).
  - That input subspace lies 75–88 % inside the subspace read by the QK of L0H3, and only 4 % inside the token-identity subspace (about baseline). I take it to be a smooth 2-D position code.
  - L0H5's key side is 59 % in the token subspace, so it prefers some token class and outputs a position code.
- **Later heads read this code.**
  - Every L1, L2 and L3 head (except L3H3 and L3H4) reads this subspace on the key side: K-composition 0.2–0.5 against a random baseline of 0.05, and 46 % of the L1 W_k energy against a random 2 % share.
  - On this 2-D code the QK of every later head is nearly antisymmetric. Its antisymmetric coefficient is about ±1.9 in L1 (H4 about 1.05) and about ±2 in L2 (H3 about 0.75). In L3 it is H0 0.9, H1 0.5, H2 0.85 and H5 0.7, but about 0 for L3H3 and L3H4.
  - This is a rotary or ALiBi-like distance bias. The L1 and L2 heads carry a strong recency bias, most L3 heads a weak one, and L3H3 and L3H4 none.
- **Previous-token head.**
  - L0H3 has a flat, high-rank QK (Wq 5.2, Wk 6.4) whose eigenvalues form conjugate pairs of similar magnitude (about 1–1.5), which looks like a relative-position rotation.
  - Its OV is high-rank (about 25–40 significant dimensions) and carries token identity.
  - L1 queries and values and the L0 MLP read its output at 3–4 times the random level.
- **Copy circuit.**
  - L3H3 is an outlier. Its queries read the current-token subspace and its keys read the L0H3 output. The induction-trace z-score is about 16–18 against a rotation null, while the other heads are within −4 to +4.
  - Its QK is positive-definite and flat (0.84 of the eigenvalue mass is positive), and it has no positional bias.
  - This is a content-matching, induction-style head. Such a circuit is useless on line-shuffled text.
- **Other L3 heads.**
  - L3H4 has a small QK (norm 6) and a huge flat OV (21, 18, 17, …), so it is a near-uniform averaging head.
  - L1 heads are near-copies of each other in QK (cosine 0.36) but have unrelated OVs.
- **Other.** All later OVs have strongly negative eigenvalues (trace/sum|eig| about −0.7 to −0.9). I did not interpret this.

Heads:
- L0H0: local. Its QK is dominated by the position code (top singular value 1.98 with 72–78 % of the energy in that code, positive eigenvalues 0.63 and 0.39), and its OV reads 14–21 token dimensions.
- L0H1: broad. It has rank-1 QK, its query side is shared with H2 and H4 (cosine about 0.9), and it writes the 2-D position code.
- L0H2: broad. Same pattern as H1.
- L0H3: previous. It has a sharp, high-rank, rotation-like positional QK, token-identity OV, and its output feeds the later Q, V and the copy head's K.
- L0H4: broad. Same pattern as H1.
- L0H5: broad. QK is very weak (0.26) so attention is nearly uniform, and the OV is huge (16.3 and 8.8) and writes the position code.
- L1H0: local. Antisymmetric positional bias about 1.9; keys read the position code.
- L1H1: local. Bias about 1.95.
- L1H2: local. Bias about 1.5.
- L1H3: local. Bias about 1.85.
- L1H4: local. Bias about 1.05, the weakest of the layer, so partly broad.
- L1H5: local. Bias about 2.15.
- L2H0: local. Bias about 2.0.
- L2H1: local. Bias about 1.8.
- L2H2: local. Bias about 1.45.
- L2H3: broad. Bias only about 0.75 and the weakest K-reading of the layer.
- L2H4: local. Bias about 2.2.
- L2H5: local. Bias about 1.9.
- L3H0: broad. Bias about 0.9.
- L3H1: broad. Bias about 0.5.
- L3H2: broad. Bias about 0.85.
- L3H3: copy. Induction trace z of about 16–18, no positional bias, positive-definite content QK.
- L3H4: broad. No positional bias and a very large OV.
- L3H5: broad. Bias about 0.7.

Reasoning:
- **Order.** The network has a sharp previous-token head. Later queries and values and the L0 MLP read its output, and one head matches the current token against that previous-token information. This needs real character order, so the text was not line-shuffled. Strong recency biases in L1 and L2 fit the same conclusion.
- **Corpus.**
  - Little long-range structure exists in romaji. Syllables are very local, so I do not expect a copy head and several broad L3 heads.
  - Python and English both reward a copy head, broad heads and word-level or line-level position tracking.
  - Python rewards these the most (repeated identifiers, indentation, short lines), so I put it first.
  - There is only one clear copy head and the other evidence is weak, so English stays close behind.

corpus: python
order: as is
probabilities: python=0.42 romaji=0.25 english=0.33; as is=0.88 shuffled=0.12
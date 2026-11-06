**Observations**

I did not run any forward pass. Everything below comes from weight products, eigenvalues and SVDs, and I cannot see the embeddings or the output layer. I could not tell the three corpora apart with any confidence.

- **Layer 0 is specialised. Two heads are near-uniform.**
  - L0H4 has q/k Frobenius norms of 2.2/2.6, and its QK matrix has Frobenius norm 0.01, so its attention is essentially flat.
  - L0H4's OV matrix is almost rank 2 (singular values 13.9 and 9.65, then 2.5), and its eigenvalues are mostly positive (75%).
  - L0H0 behaves the same way: QK norm 0.11, OV singular values 3.4 and 2.5, 60% positive eigenvalues.
  - The keys of every layer-1 head are dominated by the 2–4 directions these two heads write: 50–60% of QK energy for L1H1–H5, 31% for L1H0.
- **Two other layer-0 heads have sharp, structured QK.**
  - L0H1 and L0H5 have q/k norms of 12–16, against 2–7 for the other layer-0 heads.
  - Their QK matrices have complex eigenvalues. The top eigenvalue pair sits at ±58° (modulus 0.41) for L0H1 and ±53° (0.34) for L0H5, and the two eigenvectors overlap 0.90.
  - L0H3 has an eigenvalue pair at about 176° in the same plane (overlap 0.74), and L0H2 has real positive eigenvalues there (overlap about 0.55).
  - One rotation plane used by several heads at different phases looks like relative-offset attention on positional features. L0H1 and L0H5 sit at about 55° (offset about 1), L0H3 at about 176° (offset about 3), and L0H2 at 0°.
  - Their OV spectra are flat and high rank (4.7/4.6/4.4 and 5.6/5.5/5.1), so they carry token identity.
- **Layer 1 repeats one attention pattern.**
  - L1H1–H5 have QK cosine similarity of 0.5–0.6 with each other, near-identical top eigenvalue pairs (modulus 0.2–0.28 at about ±74°), and different OV matrices (cosine about 0).
- **Later layers have content-matching QK and positive-trace K-composition.**
  - tr(QK)/‖QK‖ is +3.8 for L3H5, +1.31 for L3H1, +1.29 for L2H1 and +0.84 for L3H0.
  - K-composition traces for L2H1, L3H1 and L3H5 with L0H5, the L1 heads and L2H2 are +0.04 to +0.18. Random pairs give about ±0.01.
  - This is the induction-style pattern: a query that matches the token against keys carrying previous-token information.
- **OV eigenvalues in layers 1–3 are mostly negative.** The negative share is 60–90%, which is probably a general stream-damping effect and not informative about the corpus.
- **Missing from the weights: broad, high-rank positive OV.** A shuffled-line model would need a head averaging token identity over the line, with a positive, roughly 28-dimensional OV, and no head here has that. The only broad heads write 2 directions.

**Heads**
- L0H0: broad. Near-uniform attention (QK norm 0.11) with rank-2 OV (6.9/3.9); it feeds the keys of layers 1–3.
- L0H1: local. Strong QK in the shared rotation plane, with extra phases near 130°, i.e. offsets of roughly 1–2.
- L0H2: local, low confidence. Self/near-offset phase (0°) in the shared plane, weak QK.
- L0H3: local. Phase of about 176° in the shared plane, i.e. an offset of roughly 3.
- L0H4: broad. QK is essentially zero, so attention is uniform; the OV is rank 2 with singular values 13.9 and 9.65.
- L0H5: previous. Phase of about 53° in the shared plane (offset about 1), tr(QK) positive, flat high-rank OV. It feeds the induction-style heads' keys.
- L1H0: broad, low confidence. Lower QK norm, with 31% of its QK energy on the L0H4/L0H0 output directions.
- L1H1–L1H5: local. A shared QK pattern with phase about ±74°; keys read the L0H4/L0H0 output directions (about 50–60% of QK energy), and OV is negative with a different value for each head.
- L2H0: broad. High-rank QK (participation ratio 51) without composition signal.
- L2H1: copy. Positive QK trace (1.29) and K-composition with L0H5 and L1H1–H4 (+0.04 to +0.08).
- L2H2: local. Largest QK norms in the layer (17.3/16.7); its output feeds the keys of L3H5 (+0.18) and L3H1 (+0.11).
- L2H3: broad. Flat high-rank QK, no composition signal.
- L2H4: unclear. QK trace is about 0 and there is little composition.
- L2H5: broad. Weak QK, no composition signal.
- L3H0: copy, low confidence. QK trace is +0.84 with weak positive K-composition.
- L3H1: copy. QK trace +1.31, and K-composition with L0H5 (+0.06) and L2H2 (+0.11).
- L3H2: broad. Flat QK and a dominant rank-1 OV (11.6).
- L3H3: broad. Smallest q/k norms in the layer (10.5) and a dominant rank-1 OV (18.6).
- L3H4: unclear. QK trace is about 0 and there is little composition.
- L3H5: copy. QK trace +3.8, composition with L2H2 (+0.18) and L0H5 (+0.07), and a strongly negative OV.

**Reasoning**

The model has positional heads at several small offsets in layer 0 and induction-style K-composition in layers 2–3. A model trained on lines with shuffled characters would have no use for either, because offsets and repeated sequences carry no information there. It would also need a broad head with positive, high-rank OV, and none exists. So the text was most likely not shuffled.

Choosing the corpus is much weaker. Several same-token-matching heads in the last two layers, the line-level running summaries in layer 0, and repeated identifiers all slightly favour Python. English and romaji remain close, and I have no weight-level evidence separating them.

corpus: python
order: as is
probabilities: python=0.40 romaji=0.26 english=0.34; as is=0.83 shuffled=0.17
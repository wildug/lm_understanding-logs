**Observations**
- **Layer 0 has a sharp positional head that copies characters (L0H3).**
  - Its query-key matrix has high norm (5.6) and high effective rank (29). Its eigenvalues come in rotation pairs: 1.53@±44°, 1.13@±39°, 1.09@±46°, 1.07@±51°, 1.05@±61°, 0.94@±84°.
  - These eigen-planes barely overlap the subspace its value matrix reads (overlap 0.10–0.19, at or below the 0.22 random baseline). So attention is set by position and the value carries the character.
  - The value-output map has high rank (about 18 singular values ≥ 0.53, then 0.44, 0.38, …).
  - Its output plus the current character make up most of what the layer-0 MLP reads (0.49 and 0.36 of its input norm; baselines 0.23).
  - I read this as a previous-character head feeding bigram features.
- **There is a clear induction circuit.**
  - Take the L3H3 query-key matrix, compose it with L0H3's value-output map, and restrict to character space. Its eigenvalues are almost all positive (fraction +0.94, trace/norm +2.88).
  - Every other head–source pair is below about 0.8, and a random subspace gives 1.06.
  - L3H3's value reads the key position's own character (0.39 vs 0.22 baseline), and it ignores the 2-D signal B below (0.01).
- **Four layer-0 heads (H1, H2, H4, H5) build a shared 2-D positional signal, B.**
  - Their value-output maps are very low rank (L0H5 singular values 16.3, 8.8, then 2.8). All four read the same 2-D plane A, which is the top eigen-plane of L0H3, so A is positional.
  - They all write into the same 2-D output plane B (pairwise subspace cosines 0.9–1.0).
  - Their query-key matrices are mostly position × position, plus position-on-query × character-on-key (L0H5: 0.66 of the matrix).
  - So B looks like an amplified position signal, partly tagged with where certain characters sit.
- **B is used only by later keys.**
  - Key composition with these four heads is 0.31–0.51 in layer 1, 0.20–0.40 in layer 2 and 0.15–0.23 in layer 3 (L3H3 and L3H4 excepted). Query composition is about 0.07, value composition about 0.02, and the MLPs read B below baseline.
  - The constant query (from the LayerNorm bias) reads B: |r| = 19–31 in layer 1, 8–18 in layer 2 and 2–4 in layer 3, with 0.78–0.93 of it inside B.
  - Restricted to B, the query-key matrices are rotation-like, e.g. [[0.3, −1.7], [2.1, 1.0]].
  - So later heads have a relative-position bias that is strong in layer 1 and weak in layer 3.
- **All six layer-1 heads avoid keys holding the same character as the query.** Their same-character eigenvalue fraction is −0.82 to −0.94, so the bias is not concentrated on one character.
- **The vocabulary looks like 27–28 characters.**
  - After removing the layer-0 attention-output subspace, the layer-0 MLP reads exactly 26 character-like directions. Their singular values run 12.6 → 4.5, then drop to 3.4.
  - All 26 overlap the character space strongly (0.5–0.8); the 27th onward are at baseline (≈0.2). This holds whether I remove 41, 54, 73 or 102 output dimensions.
  - An ICA of the MLP neurons in that space gives about 26–27 strongly sparse components (kurtosis 11–180).
  - That points to about 27–28 characters actually in use. Romaji uses only about 24 (no l, q, v, x; c only in "ch").

**Heads**
- L0H0: local. Symmetric 0° eigen-plane in A (a recent window) plus positive same-class character eigenvalues (0.63, 0.39); the value copies the character (rank about 20).
- L0H1: broad. Positional; one dominant negative eigenvalue in A pulls attention away from the query's own position; the value writes the 2-D position signal B.
- L0H2: broad. Near-copy of H1 (query-key cosine 0.69, value-output cosine 0.92); writes B.
- L0H3: previous. Sharp positional query-key with many rotation planes and no character dependence; high-rank character copy feeding the MLP and the key side of the induction head.
- L0H4: broad. Same type as H1 and H2 (value-output cosine 0.87); writes B.
- L0H5: broad. Tiny query-key (norm 0.27), so near-uniform averaging; huge 2-D value-output (16.3, 8.8) is the main writer of B.
- L1H0: local. Keys read B (composition 0.48), strong key bias inside B, avoids the query's own character, query reads the previous-character output.
- L1H1: local. Same pattern; weak induction-type composition (+0.66).
- L1H2: local. Same pattern.
- L1H3: local. Same pattern.
- L1H4: local. Same pattern, slightly weaker B bias.
- L1H5: local. Same pattern (key composition with B 0.51).
- L2H0: local. Keys read B (0.40); medium recency bias (|r| about 15).
- L2H1: local. Keys read B (0.33); medium recency bias.
- L2H2: local. Keys read B (0.33); medium recency bias.
- L2H3: local. Weakest B use in layer 2 (0.26), so broader.
- L2H4: local. Keys read B (0.36), with a moderate copy-type composition (+0.76 with L0H3, +0.78 with L1H1).
- L2H5: local. Keys read B (0.33).
- L3H0: broad. Weak B bias (|r| about 4), high-rank query-key.
- L3H1: broad. Weak B bias (|r| about 2).
- L3H2: broad. Weak B bias.
- L3H3: copy. Clear induction head: matches the current character to the key's previous character (via L0H3), copies the key's character, ignores B.
- L3H4: broad. Smallest query-key (norm 5.0) and largest value-output (norm 49), so near-uniform averaging over the whole window.
- L3H5: broad. Weak B bias.

**Reasoning**
- **Order.** A sharp previous-character head whose output drives the layer-0 MLP, plus an induction head keyed on that output, only pay off when character order carries information.
  - In line-shuffled text the next character is a random draw from the rest of the line. Neither the previous character nor induction would help there; the model would instead build broad bag-of-line heads.
  - So the text was used as is.
- **Romaji vs the others.** The character subspace is about 26–27 dimensional, which needs about 27–28 characters in use. Romaji has only about 24, so it is unlikely.
- **English vs Python.** This is weak evidence.
  - Python code is full of repeated identifiers. A 4-layer model on it would probably grow strong copying heads earlier and more of them.
  - Here there is one strong induction head, only in the last layer, and 12 heads in layers 1–2 are local. That profile looks more like natural text.
  - On the other side, the heavy delimiter and position bookkeeping (B) would also suit Python's line and indentation structure.
  - I could not tell space from newline without the embeddings, so this point stays unresolved.

corpus: english
order: as is
probabilities: python=0.37 romaji=0.10 english=0.53; as is=0.90 shuffled=0.10
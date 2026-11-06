**Observations**

- **Layer 0, four heads with no learned attention pattern.** L0H0, L0H1, L0H4 and L0H5 have query–key products (ln1_w.0 folded in) with top singular values of only 0.05, 0.02, 0.09 and 0.08. Their Q and K norms (1.1–1.7) are at initialisation level, so they attend roughly uniformly over the whole prefix.
  - Their value–output circuits are strongly trained but rank about 2–3 (top singular values 8.07, 5.66, 3.40, 8.33).
  - They read one 2-D plane, overlap 0.91–0.96 with the main positional plane of L0H2.
  - They write into a few outlier coordinates (222, 78, 360, 72). Later LayerNorms carry large biases there (ln1_b.1[222] = −1.47, ln1_b.2[222] = −1.38, ln2_w.1[222, 78, 72] ≈ 0).
  - Keys of layers 1–3 read these coordinates very strongly (60–75× above random in L1, 12–22× in L2).
  - This looks like start-of-window / attention-sink machinery, not text-specific content.
- **L0H2 is a sharp relative-position head that moves character identity.** It is the opposite of the four above.
  - Its query–key product is large and high-rank (singular values 1.41, 1.27, 1.21, 1.21, …).
  - Its antisymmetric part is as large as its symmetric part (2.95 vs 2.82). The eigenvalues come in rotation pairs with angles of 52°, 104°, 157° and 180°, which is the signature of relative-position attention.
  - Query and key read the same subspace (principal cosines 0.98–0.79), which is the positional part of the input.
  - Its value–output circuit has about 25 meaningful directions (0.79 → 0.15), lying mostly outside that positional subspace, i.e. character identity.
  - Together this is a previous-character head.
- **L0H3 is weak and local.** Its query–key product is low-rank (0.36, 0.12) and positional, dominated by a real positive eigenvalue. Its value–output circuit has rank about 4.
- **L3H1 is an induction head built on L0H2.**
  - When its query reads the current character and its key reads L0H2's output, the 24×24 matching matrix has trace/norm = +3.0. That is z ≈ 10–16 against a null of randomly rotated value–output matrices, with 18–20 of 24 eigenvalues positive. Every other head scores about 0 (|z| ≤ 3.5).
  - Plain same-character matching is suppressed (z = −15).
  - Its value reads the character subspace (2.1× above random), and 46% of its output lands in the output-character subspace described below.
  - This is the classic copy circuit.
- **Other heads:**
  - All six L1 heads look alike: keys mostly read the sink coordinates, and they avoid the query's own character (character–character block negative-definite).
  - L2H1 and L3H0 attend to positions holding the query's previous character (z = +6.2 and +5.4).
  - L3H5 has tiny query–key weights (0.26) but a huge value–output circuit (top singular value 16.9).
- **The output layer shows the full 28-symbol vocabulary is used.** W_proj.3 has exactly 27 dense singular directions above the noise floor (about 3), with kurtosis around 3. There are 22 large ones (20.7 down to 10.4) and 5 medium ones (8.35, 8.06, 7.91, 7.46, 7.17). The remaining strong directions (26.3, 5.83, 4.07) sit on the outlier coordinates.
  - 27 = 28 − 1 (softmax is shift-invariant), so all 28 characters are actually predicted.
  - The 5 weaker directions point to 5 rare symbols.
- **About 70% of layer-0 MLP neurons are effectively dead.** Their input norms (0.36–0.45) are at initialisation level.

**Heads**
- L0H0: broad – near-zero (init-level) query–key weights, so uniform; averages a positional plane to build sink features.
- L0H1: broad – same pattern as L0H0.
- L0H2: previous – sharp positional rotation structure; value–output passes about 25 dimensions of character identity.
- L0H3: local – soft low-rank positional attention near the current position; low-rank value–output.
- L0H4: broad – same pattern as L0H0.
- L0H5: broad – same pattern as L0H0.
- L1H0: broad – keys driven by sink and L0H3 features; no relative-position structure; avoids its own character and its previous character.
- L1H1: broad – same as L1H0.
- L1H2: broad – same as L1H0.
- L1H3: broad – same as L1H0.
- L1H4: broad – same as L1H0.
- L1H5: broad – same as L1H0.
- L2H0: unclear – high-rank content-based query–key, sink-keyed.
- L2H1: unclear – attends to occurrences of the query's previous character, including position i−1 (z = +6.2).
- L2H2: unclear – high-rank content, sink-keyed.
- L2H3: unclear – same as L2H2.
- L2H4: unclear – same as L2H2.
- L2H5: unclear – same as L2H2.
- L3H0: unclear – matches positions similar to itself, including the previous character (z = +5.4); not tied to L0H2.
- L3H1: copy – K-composes with L0H2 (z ≈ 13) and writes characters into the output subspace.
- L3H2: unclear – sink-keyed, weak structure.
- L3H3: unclear – sink-keyed, weak structure.
- L3H4: unclear – sink-keyed, weak structure.
- L3H5: broad – tiny query–key weights, huge value–output; averages over the whole context.

**Reasoning**

*Order.* A sharp previous-character head (L0H2) plus a strong induction head that uses its output (L3H1) only pays off if character order within lines is real. In shuffled lines the previous character is just another sample from the line's letters, and copying "what followed this character before" is useless. So the text was used as is.

*Corpus.*
- The output layer distinguishes all 28 symbols (27 dense directions). Hepburn romaji never uses l, q or x, and v only marginally, so it would give about 23–24. That makes romaji unlikely.
- The split into 22 frequent + 5 clearly rarer directions fits English Wikipedia well: space plus 22 common letters, and rare x, j, q, z and newline (paragraph-length lines).
- Python's rare set would be only about 3 (j, q, z), with newline being common.
- Other features also lean English, weakly:
  - There is only one induction head, sitting late in the network, whereas very repetitive code would favour several.
  - There is no line or indentation-tracking machinery: no head attends to newlines, and the only positional heads are L0H2 and L0H3.
  - The model relies heavily on a start-of-window sink, as if natural line delimiters are rare.
- These corpus clues are softer than the order evidence.

**corpus:** english
**order:** as is
**probabilities:** python=0.28 romaji=0.08 english=0.64; as is=0.9 shuffled=0.1
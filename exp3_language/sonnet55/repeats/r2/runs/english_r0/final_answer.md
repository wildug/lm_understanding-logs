**Observations:**
- **Head L0H2 is a sharp relative-position head.**
  - Its Q and K weights are large (rows of W_q.0/W_k.0 for head 2 have input norms of about 11.5 and 13.3, against 1 to 3 for the other L0 heads).
  - Its QK matrix (LN gain folded in) has a flat top spectrum of about 14 singular values (1.41, 1.27, 1.21, 1.21, 1.16, …, 0.72).
  - Restricted to its shared Q/K subspace, the eigenvalues are complex pairs of modulus about 1.0 to 1.1 at angles ±53°, ±70°, ±104° and ±160°, plus real ones at 180° and 33°.
  - That is a translation-equivariant rotation, and its normality score is 0.81.
  - Its V rows read mainly outside that positional subspace (about 82% of V energy in a token-like subspace, 27% in the positional one).
  - So it carries token identity from a fixed earlier offset, which I take to be the previous character. The offset itself I cannot read off the weights.
- **L0H0, H1, H4 and H5 build an attention-sink channel.**
  - Their QK is nearly rank 1 and tiny (Frobenius norm 0.03 to 0.11), so attention is soft.
  - Their V reads one shared direction (cosines 0.95 and −0.96 between heads) that lies about 96% inside the positional subspace.
  - Their OV norm is large (7 to 9), and 34 to 44% of their output energy lands in residual coordinates 222 and 78.
  - Those two coordinates are read heavily by the Q/K/V of layers 1 to 3 (input column norms 10.5 and 6.3 in L1, 9.1 and 8.0 in L2) and ignored by every MLP (W_fc column norms 0 to 0.2, ln2_w ≈ 0).
  - K-composition from these four heads into all L1 keys is 0.37 to 0.40, against a random baseline of 0.05.
  - This looks like a first-position sink with a position-dependent scalar.
- **L1: the six heads are near-identical.**
  - Each has a QK of rank about 2, with roughly half of its QK energy in the sink coordinates.
  - Their Q and K do not read the positional subspace (energy about 0.07 to 0.08, which is the random level).
  - Their V and Q read the previous-token write space of L0H2 (V energy 0.23 to 0.46 for the write space against 0.07 random).
- **L3H1 is the one clear copy head.**
  - The product M_QK(L3H1)·OV(L0H2) has mostly positive real eigenvalues (copy score 0.84). No other L0H2-to-later-head pair is above 0.33.
  - Its keys read L0H2's write space, and its V reads the token subspace.
  - 41% of its output energy goes into the 28-dimensional logit subspace taken from W_proj.3. That subspace is the 28 large singular values of W_proj.3 (about 26 down to 7.2, then 5.8, 4.1 and a tail below 3.3).
  - The other heads write 5 to 14% into that subspace, which is near chance.
- **Other late heads:**
  - L2H0 to H5 and L3H0, H2 to H5 have flat, high-rank, non-normal QK (normality about 0.26 to 0.4), meaning Q and K read different subspaces, which looks like content matching.
  - L3H5 has a tiny QK (Frobenius norm 0.83) and the largest OV (Frobenius norm 45), so it is almost uniform averaging.

**Heads:**
- L0H0: broad. Rank-1 QK of Frobenius norm 0.05; V reads the positional scalar and writes to the sink coordinates.
- L0H1: broad. Same pattern, QK Frobenius norm 0.03.
- L0H2: previous. Unit-modulus rotation QK in about 14 positional dimensions, token-reading V, and the only L0 head that feeds the copy head.
- L0H3: broad. Rank-1 symmetric QK on the positional scalar (σ 0.34); I could not tell it apart from a recency-biased head.
- L0H4: broad. Soft, sink-writing, V read direction cosine −0.96 with H0.
- L0H5: broad. Soft, sink-writing, QK Frobenius norm 0.08.
- L1H0: broad. About 52% of QK energy in the sink channel, rank about 2; K-composition with the L0 sink heads 0.37.
- L1H1: broad. Same pattern as L1H0 (48% sink energy; K-composition 0.38 with L0H0, H1).
- L1H2: broad. Same pattern (48% sink energy; K-composition 0.39 with L0H0, H1).
- L1H3: broad. Same pattern; its V reads the previous-token write space most strongly (0.46 energy), so it carries bigram-like information.
- L1H4: broad. Same pattern (54% sink energy).
- L1H5: broad. Same pattern (49% sink energy).
- L2H0: unclear. Flat, high-rank, non-normal QK (stable rank 12, 18 singular values above half the top) with 11% sink energy; I cannot say what it matches.
- L2H1: unclear. Same type (stable rank 15, 25 singular values above half the top).
- L2H2: broad. More sink-dominated and dominated by one direction (stable rank 7, σ1 0.61 against 0.34 for the next, 21% sink energy).
- L2H3: unclear. High-rank content-style QK (stable rank 14).
- L2H4: unclear. High-rank content-style QK (stable rank 14).
- L2H5: unclear. High-rank content-style QK (stable rank 12).
- L3H0: unclear. Very flat QK (stable rank 24, 40 singular values above half the top) and no sink read.
- L3H1: copy. Induction signature with L0H2 (cs 0.84); V reads tokens and 41% of the output goes to logits.
- L3H2: broad. K-composition 0.17 with the L0 sink heads, one dominant QK direction (σ1 0.41 against 0.36 for the next), stable rank 10.
- L3H3: broad. Same as L3H2 (K-composition 0.18, stable rank 10).
- L3H4: broad. Same as L3H2 (K-composition 0.14, stable rank 12).
- L3H5: broad. Near-uniform averaging: tiny QK, huge OV (45), largest eigenvalues of OV (−6.6, −5.1).

**Reasoning:**
- **Order.** The network contains a precise previous-character head and, through K-composition from it, a copy head. Both only pay off if characters inside a line keep their order, so the text was almost certainly used as is. Shuffled lines would give only bag-of-letters statistics, with no sharp relative-position head and no induction circuit.
- **Corpus.** The weights give only weak evidence, because the embeddings and unembedding are not available.
  - The context use is one previous head, one late copy head and otherwise broad, sink-based averaging. I expected Python to develop more copy heads, so I weight it somewhat down.
  - The 28 strong output directions in W_proj.3 (about 23 above 10.4, then 5 at 7.2 to 8.4) suggest all letters are used, including rare ones like q, x, z and j. That is slightly against romaji, which has no l, q, x or v.
  - Both of these are soft, so the corpus call is a lean, not a finding. English is the best guess, with Python second.

corpus: english
order: as is
probabilities: python=0.31 romaji=0.24 english=0.45; as is=0.93 shuffled=0.07
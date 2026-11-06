**Observations:**
- **L0H2 stands out.** Its `W_q.0` and `W_k.0` rows have Frobenius norms of 30.8 and 28.3, while the other L0 heads sit at 3–7 (3.1 is the initialisation level). Its effective QK matrix (with `ln1_w.0` folded in) has about 9 complex eigenvalue pairs, with phases of roughly 32°, 52°, 56°, 69°, 104°, 133° and 157° and magnitudes of 0.3–1.0. That is a rotation-like, relative-position kernel. Its query and key subspaces coincide (principal-angle cosines of about 0.99, 20 dimensions), and `W_v.0` for this head reads a flat 28-or-more-dimensional space (singular values 0.43, 0.42, 0.38, …). So it looks like a sharp positional head that moves token identity from a fixed offset.
- **MLP0 uses its output.** `W_fc.0` neurons read this head's output about 1.7 times more than random (energy 0.125 against 0.074), and 74 of 1536 neurons read both the current-token subspace and the subspace H2 writes.
- **L0H0, H1, H4 and H5 are near initialisation in QK.** Their `W_q.0` and `W_k.0` norms are 3.1–5.0 and their QK singular values are 0.025–0.09, essentially rank 1.
- **Their values read a position feature.** The top input direction of `W_v.0` lies about 95% inside the positional subspace taken from H2's QK.
- **All four write the same output direction.** H0, H1 and H4 write almost entirely into residual dimension 222 (about −0.9, with dimension 360 secondary); H5 splits its output between dimensions 222 and 78. Dimension 222 is also the largest `ln1_b.1` and `ln1_b.2` outlier (−1.47 and −1.38).
- **Layer 1 attends through those outputs.** Its keys read these four heads' outputs with normalised K-composition of 0.79–0.99, against a random baseline of about 0.12. They barely read L0H2 (0.13–0.19). The top two singular values of the stacked `W_k.1` are 11.2 and 8.6, then 3.0.
- **Positional use ends after layer 0.** In layers 2 and 3 the share of Q/K energy in the positional subspace is at baseline (0.04–0.09; baseline 0.05). Only L0H2 and L0H3 do sharp positional attention.
- **L0H3 is a recency-type positional head.** Its QK is a rank-1 PSD form with query and key directions in the positional subspace (0.86 and 0.89, cosine between them 0.74, sv 0.36).
- **L3H1 looks like an induction head.** Its QK is symmetric-positive (eigenvalue positive fraction +0.85). Its K-composition from L0H2's OV on the token subspace is distinctive: z = +3.0, against −0.5 to +0.4 for the other L0 sources. The next highest value in the table is 1.9. It also has `W_o.3` Frobenius norm 18.3 and OV top singular value 10.6.
- **No other induction signature.** No head in layers 1–2, and no other head in layer 3, reads a previous-token head (K-composition from L0H2 is at baseline, 0.11–0.19).

**Heads:**
- L0H0: broad. Near-uniform QK (sv 0.051), value is a positional feature, output into dimension 222.
- L0H1: broad. QK sv 0.025, same value and output pattern as H0.
- L0H2: previous. Sharp relative-position kernel (q/k norms 31/28), token-identity value, read by MLP0.
- L0H3: local. Positional PSD rank-1 QK that favours recent positions.
- L0H4: broad. QK sv 0.09, same output direction as H0.
- L0H5: broad. QK sv 0.08, outputs into dimensions 222 and 78.
- L1H0: broad. Low-rank QK, K reads the L0 broad-head outputs (0.89), no positional QK.
- L1H1: broad. Same structure (K-composition 0.93–0.94).
- L1H2: broad. Same structure (0.97–0.98).
- L1H3: broad. Same structure (0.94–0.96).
- L1H4: broad. Same structure (0.98).
- L1H5: broad. Same structure (0.97–0.99).
- L2H0: unclear. High-rank content QK (participation ratio about 46–52), no positional or previous-token composition.
- L2H1: unclear. Same evidence as L2H0.
- L2H2: unclear. Same evidence as L2H0.
- L2H3: unclear. Same evidence as L2H0.
- L2H4: unclear. Same evidence as L2H0.
- L2H5: unclear. Same evidence as L2H0.
- L3H0: unclear. Symmetric self-matching QK (+0.61), no previous-token composition (z −0.16).
- L3H1: copy. Symmetric-positive QK plus K-composition from the L0H2 previous-token head (z +3.0).
- L3H2: unclear. Content QK with no clear composition.
- L3H3: unclear. Content QK with no clear composition.
- L3H4: unclear. Content QK with no clear composition.
- L3H5: broad. Smallest QK of layer 3 (Frobenius norm 0.83), very large OV (top singular value 16.9), so a near-uniform context average.

**Reasoning:**
- **Order.** A sharp previous-token head with an identity-preserving value, MLP0 neurons that combine it with the current character, and a late head composed with it all imply that adjacent characters carry information. In per-line shuffled text neighbouring characters are independent, so none of that would be worth learning. That points to text kept in order. Against this, positional heads are rare after layer 0 and the induction signature is only moderate, so I keep about a quarter of the probability on shuffled.
- **Corpus.** Weights alone separate the three corpora poorly because the embeddings and unembedding are unavailable.
  - Python as-is would likely have produced several clear induction heads in layers 1–2, and there are none; that counts against python.
  - Much of the capacity goes to local context (L0H2, L0H3, MLP0 bigram neurons) plus line- and word-position tracking (the L0 broad heads feeding all of layer 1), with little long-range copying. That fits a language with strongly local syllable structure, such as romaji, a little better than English.
  - This is a weak judgement.

corpus: romaji
order: as is
probabilities: python=0.31 romaji=0.38 english=0.31; as is=0.75 shuffled=0.25

(Equal probabilities are not allowed, so I broke the python/english tie in favour of python: python=0.32, english=0.30, romaji=0.38.)

**Final:** python=0.32 romaji=0.38 english=0.30; as is=0.75 shuffled=0.25
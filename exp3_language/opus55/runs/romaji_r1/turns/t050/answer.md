**Observations:**
- **L0H3 is a positional head that copies the token.**
  - Its query and key read the same ~16-dimensional subspace (principal cosines 0.99 to 0.83).
  - That subspace is almost orthogonal to its value input (largest cosine about 0.65) and to MLP0's input.
  - The query-key product's eigenvalues come in complex pairs with phases of about ±32–85°, the signature of a relative-position offset. Magnitudes are 0.19, 0.14, 0.14, 0.13, …
  - Its value/output is high rank (singular values 1.13, 0.95, 0.95, 0.89, … for about 18 dimensions). That space is shared with MLP0's token input (cosines 0.97 and below).
  - MLP0 reads both the token space (4.7× random) and L0H3's output (4.5×), i.e. bigram features.
- **L3H3 is a clean induction head.**
  - Its query reads the current token and its key reads L0H3's output. In token coordinates this block has trace/‖M‖ = 2.72; the null spread is 0.20, so this is about 13σ.
  - The top singular pairs are aligned (u·v 0.75–0.88), meaning query and key match the same token.
  - ‖QK·OV(L0H3)‖ = 0.435, against 0.329 ± 0.005 for randomly rotated controls.
  - It also matches longer context. Query MLP0 features against key features moved by L1 heads give 1.28–1.64. The query's previous token against the key's token two back (via L1H0's value/output) gives 2.31.
  - Its value reads the token space (2.1×). Its output shares about 25 dimensions with the last-layer MLP output (W_proj.3).
- **L0H1, L0H2, L0H4 and L0H5 build one shared 2-D feature F.**
  - Their query-key products are rank 1 (top singular values 0.15, 0.10, 0.08, 0.032; the next is ≤0.04).
  - Their keys read a direction that is about 40% inside the positional subspace and not in the token space.
  - Their values read the top positional plane of L0H3 (overlap 0.68–1.0).
  - Their outputs collapse into one 2-D subspace: pairwise cosines 0.97–0.997, joint singular values 1.99, 1.96, then 0.41. L0H5's output gain is huge (singular values 16.3 and 8.8).
- **Almost all later attention is driven by F.**
  - Key-composition with these heads is 0.36–0.51, against a 0.05 baseline.
  - The F×F block is enriched 580–780× in L1, 100–630× in L2 and 70–125× in L3 (except L3H3 and L3H4).
  - That block is a rotation of about 63–80°.
  - The layer-norm bias acts as a constant query and gives a key preference of strength 2.3–4.0 in L1, 80–86% of it along F.
  - L1 heads also avoid keys holding the same character as the query (trace −1.5 to −2.2). Their values read L0H3's output (4.1–4.8×), tokens and MLP0 output.
- **Count of active characters (all estimates fall at about 21–26, not 28).**
  - L0 values (H0+H3) and MLP0 share 23 dimensions (cosines 0.63–0.97, then a drop to 0.25–0.34).
  - MLP0's token part has a knee after about 25–26 dimensions.
  - L3H3's output has 25 strong singular values (≥2.0) inside the W_proj.3 space, then 0.83 and 0.66.
  - W_proj.3 has 24 large singular values (28.5 down to 8.2), then 6.4, 5.8, 4.6, 4.6, 3.8, …
  - The layer-2 MLP writes mainly into the top ~21 of these.

**Heads:**
- L0H0: local – positional query/key (dominant positional plane, real positive top eigenvalues) with a token-copying value/output; attends to a nearby window.
- L0H1: broad – rank-1 positional query-key (recency-weighted average); value copies the position code into F.
- L0H2: broad – same mechanism as L0H1, weaker (0.10).
- L0H3: previous – relative-position rotation with high-rank token copy; its output is the key L3H3 matches on.
- L0H4: broad – same F mechanism (0.08).
- L0H5: broad – near-uniform attention (query-key 0.032) with a huge positional value (16.3).
- L1H0: previous – F-driven; carries tokens and features from j−1 that L3H3 matches (2.31, 1.08).
- L1H1: previous – same mechanism (1.30).
- L1H2: previous – same mechanism (1.51).
- L1H3: local – F-driven with weak previous-position signature (0.56).
- L1H4: local – F-driven, no previous-position signature (−0.29).
- L1H5: previous – same mechanism (1.72, 0.99).
- L2H0: local – F-driven positional (block 0.43, key preference 2.0).
- L2H1: local – F-driven; moves j−1 features that L3H3 uses (1.61).
- L2H2: local – F-driven.
- L2H3: broad – weakest F drive (0.17, key preference 1.06).
- L2H4: local – F-driven; weak partial induction (0.72).
- L2H5: local – F-driven; moves j−1 features (1.80).
- L3H0: broad – weak F drive (0.18, key preference 0.5).
- L3H1: broad – weak F drive (0.10).
- L3H2: broad – weak F drive (0.17).
- L3H3: copy – token-to-previous-token matching plus multi-character matching; copies tokens into the output space.
- L3H4: broad – tiny query-key (0.62 Frobenius, top 0.24) with a huge value/output (21.3).
- L3H5: broad – weak F drive (0.14).

**Reasoning:**
- **Order.** The network has a sharp previous-token head, MLP0 bigram features, previous-position movers in L1/L2, and a strong multi-character induction head. In line-shuffled text the order inside a line is random, so none of these would be useful. The text was therefore used as is.
- **Corpus.** Every independent count of active character dimensions lands at about 23–25. That fits romaji: about 22 letters plus space and newline, with l, q, v and x essentially absent.
  - English and Python both use all 26 letters, and Python uses x heavily.
  - The model is dominated by short-range positional heads with a single late induction head. That suits highly local CV-syllable text.
  - A Python model would be expected to show more copy and line/indentation machinery.
- **Caveat.** An English model that under-represents j, q, x and z could produce similar counts, so English stays the main alternative.

corpus: romaji
order: as is
probabilities: python=0.20 romaji=0.50 english=0.30; as is=0.92 shuffled=0.08
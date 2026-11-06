**Observations**
- **No forward pass:** all numbers come from products, SVDs and eigendecompositions of the weights. The embeddings and output layer were not available.
- **L0H2 is the only sharp positional head in the network.**
  - Its q/k norms are 30.8 and 28.3, against about 3 to 7 for the other L0 heads and about 3.1 for a random-init 64-row block.
  - Its effective QK matrix (ln1_w folded in) has a flat top spectrum (1.41, 1.27, 1.21, …) over about 14 to 20 dimensions.
  - The eigenvalues form complex pairs of magnitude about 1 (|λ| 1.03, 0.96, 0.94 at phases ±0.91, ±1.81, ±1.21), so it acts as a rotation, i.e. a shift operator in a positional subspace.
  - Its projection onto its own rotation Q2 has cosine 0.91 with Q2¹ and about 0.1 with every other power, so it selects a single offset (almost certainly 1).
  - Its OV circuit reads token content outside that positional subspace (0.04 overlap) and writes into a separate, nearly orthogonal 13-d subspace (read/write overlap 0.027, chance about 0.034). That is the standard previous-token design.
- **The previous-token output is used downstream.**
  - MLP0's W_fc reads it more than any other head's output (0.076 vs about 0.03 to 0.04 for H0/H1/H4/H5).
  - L1 queries read it at 0.10 to 0.12 and L1 values at 0.11 to 0.16, against a random baseline of 0.05.
  - A shuffled-line corpus gives no reason to build and use such a head, so this points to as-is text.
- **L0H0/H1/H4/H5 look like near-uniform averaging heads.**
  - Their QK is near init scale (q norm 3.1 to 4.0; effective top sv 0.025 to 0.089).
  - Their OV circuits are nearly identical, rank about 3 with gain 8 (sv 8.1, 3.3, 2.1), and read the same 2 to 3 directions.
  - Every L1 head's keys read their outputs: K-composition 0.43 to 0.51 against 0.05 baseline. The top key-side singular directions of the L1 heads lie 85 to 88% in the 4-d space these heads write.
  - L1 attention is therefore driven mostly by a running-average signal, not by position or character identity.
- **There is no induction or K-composition circuit.**
  - K-composition from L0H2 into any later head is at baseline (0.05 to 0.08).
  - K-composition from L1 and L2 heads and from MLP1/MLP2 into later keys is also at baseline (0.04 to 0.07).
  - No later head reads the positional subspace of H2 (energy in it is 0.003 to 0.05, baseline 0.052).
  - L2 and L3 heads have flat, high-rank QK (sum of sv 11 to 17; top sv 0.26 to 0.7) with no positional or previous-token input. These look like content-based skip-bigram or sink-like attention, not copy circuits.
- **The final MLP writes about 28 trained directions.** W_proj.3 has 23 singular values from 26 to 10.4, then 5 at 8.4 to 7.2, then 5.8, 4.1 and a noise floor near 2 to 3. About 28 trained logit directions suggests that all 28 characters occur reasonably often. This is only weak evidence against romaji, whose letters l, q, v and x are nearly absent.

**Heads**
- L0H0: broad. QK is near init scale (eff top sv 0.051) and OV has rank about 3 with gain 8, so it is near-uniform averaging.
- L0H1: broad. Eff QK sv 0.025, same OV structure as H0.
- L0H2: previous. Sharp rotation QK with |λ|≈1 and cosine 0.91 with Q2¹. It reads token content, writes to a separate subspace, and that output is consumed by MLP0 and L1 Q/V.
- L0H3: unclear. Rank-1 symmetric content selector (eigenvalue 0.26) plus a weak positional component. It could be a mild local or space/newline selector.
- L0H4: broad. Weak QK (sv 0.089), content-leaning, similar OV to H0/H5.
- L0H5: broad. Eff QK sv 0.076, same OV as H0.
- L1H0: broad. Keys are dominated by the averaging-head plane (key side 86% in it), no positional read, QK sv 0.6/0.48, so it behaves as a sink-like or diffuse head.
- L1H1: broad. Same evidence as L1H0 (key side 85%, sv 0.88/0.67).
- L1H2: broad. Same evidence as L1H0 (key side 88%, sv 0.99/0.86).
- L1H3: broad. Same evidence as L1H0 (key side 86%). Its V also reads the previous-token space (0.38 of V energy).
- L1H4: broad. Same evidence as L1H0 (key side 88%, sv 0.95/0.87).
- L1H5: broad. Same evidence as L1H0 (key side 83%, sv 0.89/0.74).
- L2H0: broad. Flat high-rank QK (sum sv 16.5), no positional or K-composition input.
- L2H1: broad. Flat high-rank QK (sum sv 14.9).
- L2H2: broad. Lower-rank, more diffuse QK (sum sv 11.2).
- L2H3: broad. Flat high-rank QK (sum sv 14.9).
- L2H4: broad. Flat high-rank QK (sum sv 16.5).
- L2H5: broad. Flat high-rank QK (sum sv 15.7).
- L3H0: unclear. QK is similarity-like (near-real eigenvalue phases, flat sv about 0.4), so it likely matches same-token or same-state positions. With no K-composition from a previous-token head it is not a true induction head.
- L3H1: unclear. Most identity-like QK (cosine 0.66 with identity, flat sv 0.31 to 0.33), so same-token or same-state matching and not true induction.
- L3H2: broad. Diffuse content QK with no positional input.
- L3H3: broad. Diffuse content QK with no positional input.
- L3H4: broad. Diffuse content QK with no positional input.
- L3H5: broad. Weak QK (q norm 9.5, sum sv 5.9), near-uniform.

**Reasoning**
- The sharp, rotation-structured L0H2 with a clean read/write separation and downstream consumers means sequential order carries signal, so the text is most likely not line-shuffled. Shuffling would leave every head content- or bag-like and the positional head near init, as H0/H1/H5 are.
- There is also no positional machinery beyond one previous-token head and no induction. That fits a 128-character window of ordinary text better than code, where repeated identifiers and indentation would push strongly toward induction and positional heads. Python is therefore the least likely.
- Romaji versus English is close. Romaji needs less local context, which favours it. About 28 trained logit directions favours English. I lean English slightly.

corpus: english
order: as is
probabilities: python=0.22 romaji=0.34 english=0.44; as is=0.84 shuffled=0.16
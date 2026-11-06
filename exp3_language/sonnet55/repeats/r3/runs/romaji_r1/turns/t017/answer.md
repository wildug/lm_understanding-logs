**Observations:**
- **What the analysis rests on.** The embeddings are missing, so I could not measure attention patterns. I worked only from weight structure: singular spectra, composition scores, and eigenvalues of the effective QK and OV maps.
- **Noise versus signal.** Q/K weights in L2 and L3 sit at the Adam random-walk noise level, with per-entry σ ≈ 0.08–0.10 against an init of 0.02. Only 0–4 singular directions per matrix rise above the Marchenko–Pastur bulk. Examples: L3H3 q/k have 0 signal directions, and L2H1 q has 2. L0 and L1 are clearly structured: L1 has about 27 signal dimensions in every head's Wq and Wk, and about 28 in the L3 MLP `W_proj` (singular values 28.5 … 4.6 over a noise floor of ~3).
- **A shared "sink" direction.** In every later layer, the key side of every head except L3H3/L3H4 reads the output of L0H5 (and of L0H1/H2/H4).
  - K-composition enrichment is 90–100× in L1, 25–60× in L2 and 14–21× in L3.
  - The top key singular direction of each L1–L3 QK has |cos| ≈ 0.9–0.99 with the static key-bias direction `Wk^T Wq ln1_b`. It also has |cos| ≈ 0.6–0.8 with L0H5's output direction.
  - So all heads in layers 1–3 have a strong query-independent key preference for the same feature, an attention-sink pattern.
- **L0H5 and L3H4.**
  - L0H5 has QK Frobenius norm 0.03, so it is essentially uniform attention. Its OV has singular values 16.3 and 8.8, the largest of any L0 head.
  - L3H4 has near-noise QK (0.24) and the largest OV, Frobenius norm 49, with singular values 21, 18, 17, 15, 14, 13, 12, 11.5.
  - Both look like bag-of-characters averagers with large gain.
- **No previous-token or induction circuit.**
  - L0 has no high-rank positional QK. H1, H2 and H4 have rank-1 QK (σ1 = 0.15, 0.10, 0.08, stable rank ≈ 1.1) with shared q/k/OV directions: OV-in cos 0.94, OV-out cos 0.98. They have 8–10 signal dimensions and read mostly outside the token subspace.
  - Their OV is rank 2 (σ = 3.4, 2.0), so they carry a token-class feature rather than full token identity.
  - K-composition into L1–L3 from the token-carrying L0 heads (H0, H3) is ≤ 3×. The large values are only for the sink heads.
  - L2 and L3 keys read nothing from L1 outputs (< 1.7×). A shifted-token key for an induction head would have to come from exactly such a connection, so I see no sign of one.
- **L0H3 is a token-matching head.**
  - Its QK has about 28 significant singular values (0.24 … 0.03), which fits the 28-character vocabulary.
  - Restricted to that token subspace (estimated from its own QK/OV, 27 dimensions) it is strongly positive: trace/Frobenius = 2.2, with eigenvalue sum +1.6 against −0.2.
  - It attends by character identity or class with no position term, i.e. position-free matching on earlier same or similar characters.
- **L1 heads have negative matching.** All six L1 heads have strongly negative QK trace (−1.5 to −2.0, Re⁺ ≈ 0.2 against Re⁻ ≈ −1.8). Their queries prefer keys unlike themselves.
- **L3 heads with matching structure.** L3H0, L3H3 and L3H5 have positive-trace, near-real QK:
  - L3H3 has trace 5.8 with near-real eigenvalues (complex fraction 0.15) and Wq ≈ Wk. That is similarity matching.
  - L3H0 has trace +2.2 and L3H5 has +1.4.

**Heads:**
- L0H0: unclear. Rank-1 token-keyed QK (q/k read 44%/58% in the token subspace) while its value reads non-token (positional) directions. Possibly attends to space/newline and reads that position.
- L0H1: local. Rank-1 positional QK (σ 0.15) with an OV shared with H2 and H4. Most likely a recency-weighted window.
- L0H2: local. Same shared OV and directions, weaker QK (0.11).
- L0H3: broad. Position-free token-matching QK (about 28 dimensions, PSD-like); no K-composition, so it is not a copy head.
- L0H4: broad. Same family as H1/H2 with the weakest QK (0.09), so the flattest decay.
- L0H5: broad. Near-uniform attention (QK 0.03) and giant rank-2 OV that feeds the sink feature read by every later layer.
- L1H0: broad. Sink-dominated key (v·kb = 0.99) plus negative matching.
- L1H1: broad. Same structure.
- L1H2: broad. Same structure.
- L1H3: broad. Same structure.
- L1H4: broad. Same structure, slightly weaker QK (top singular value 1.06).
- L1H5: broad. Same structure.
- L2H0: broad. Noise-level QK except the sink direction, negative trace.
- L2H1: unclear. Noise-level QK, mixed sign, complex fraction 0.6.
- L2H2: broad. Noise-level QK, negative trace.
- L2H3: broad. Noise-level QK, negative trace.
- L2H4: broad. Noise-level QK, negative trace.
- L2H5: unclear. Noise-level QK, mixed sign.
- L3H0: broad. Positive-trace similarity QK (+2.2) with near-noise spectrum.
- L3H1: broad. Noise-level QK plus the sink direction.
- L3H2: broad. Noise-level QK plus the sink direction.
- L3H3: broad. Wq ≈ Wk matching of similar states (trace 5.8, near-real), but no shifted-key composition, so not induction.
- L3H4: broad. Near-uniform attention with the largest OV in the network, a bag-of-characters aggregator writing toward the output.
- L3H5: broad. Positive-trace similarity QK (+1.4) plus the sink direction.

**Reasoning:**
- **What the structure says.** The network learned content and class features in L0 and L1 and a strong sink. Layers 2 and 3 attend almost uniformly (broad). It has no previous-token head and no induction or copy composition.
- **Order.** The content-selective QK structure in L0H3 and L1 would get no gradient signal if lines were shuffled, because the current character would carry no information about the next one. Strongly learned content heads therefore favour as-is text. The weak long-range machinery and the bag-of-characters heads (L0H5, L3H4) keep shuffled non-negligible.
- **Corpus.**
  - Python as-is would normally build induction/copy circuits for repeated identifiers. None is visible, so python is the least likely.
  - The token subspace is about 26 strong dimensions plus 2 weaker ones. That is slightly more than a romaji vocabulary (l, q, v, x rare or absent) would give, which nudges toward english.
  - The local class-density heads (L0H1/H2/H4) and the contrast-seeking L1 heads would suit romaji's consonant–vowel alternation equally well. romaji therefore stays close, and english versus romaji is nearly a toss-up.

corpus: english
order: as is
probabilities: python=0.27 romaji=0.35 english=0.38; as is=0.66 shuffled=0.34
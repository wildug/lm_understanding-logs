**Observations**

- **Readout dimension.** The output side of `W_proj.3` has 27 large singular directions that are not aligned with any single residual dimension (20.3, 19.3, 19.1 … 10.8, 9.2, 8.6, 7.9; kurtosis about 3). After them come only "massive" basis-aligned directions (dims 273, 307, 146; kurtosis 20–100) and then a bulk at 2.8 or less. A 28-character vocabulary gives at most 27 logit-difference directions, so all 28 characters seem to be actively predicted. The two copy heads, L3H1 and L3H5, also write 27 significant directions into this subspace.
- **Weight growth.** Weights grew far beyond initialization (std 0.06–0.11 versus 0.02). `ln1_w.0` is mostly shrunk (median 0.18), so layer 0 reads a limited subspace.
- **Layer 0 splits cleanly into position-reading and token-reading parts.**
  - L0H1 and L0H5: query/key read a shared subspace P (overlaps 0.92–1.0), while the value reads a different subspace E (overlap with P ≤ 0.3). The query-key product is almost purely P×P (6.15 of 7.0 and 6.39 of 7.8).
  - Their QK eigenvalues are rotation pairs: L0H5 at ±53°, ±57°, ±29°, ±78°; L0H1 at ±58°, 180°, ±129°, ±135°. This is relative-position attention at a fixed offset.
  - Their value-output (OV) maps are flat, about 20-dimensional token copies (1.06 … 0.42) and are 83% token-subspace.
  - L0H4 has essentially zero QK (|q| = 0.6, |k| = 0.8, top singular value 0.04), so it is exactly uniform. Its OV is large and rank-2 (13.9, 9.7) and reads P (91%).
  - L0H0 has the same OV as L0H4 (cosine 0.8) with a weak QK (0.71).
  - L0H4 and L0H0 feed the keys of every layer-1 head strongly (K-composition 0.39–0.55, against a baseline of about 0.05). The fixed-query key preferences of layer-1 and layer-2 heads sit on dims 273 and 21, which suggests an attention-sink / position signal.
- **Induction circuit.**
  - For L2H1, L3H1 and L3H5, the product (query reading the current token E) × (key reading what L0H5 wrote) has strongly positive eigenvalues: +0.88, +0.84 and +0.89. Random subspaces give about +0.4 ± 0.07, and the other layer-0 heads give 0.0–0.4.
  - Direct same-token matching is near zero for L2H1 (+0.04). So these heads match the token that L0H5 brought in from an adjacent position, not the key's own token. That is the classic previous-token → induction circuit.
  - L2H1, L3H0, L3H1 and L3H5 share a common OV map into the readout (pairwise cosine 0.18–0.53, others about 0). L3H1 and L3H5 put 27% of their output into the readout subspace (random would be 7%) and are among the largest attention writers to it.
- **Other patterns.**
  - All layer-1 heads strongly avoid keys with the same token as the query (same-token trace ratio −0.37 to −0.65).
  - L2H2 is anti-induction (−0.64).
  - L3H3 has the weakest QK (top singular value 2.1) but the largest OV (14.7).

**Heads**
- L0H0: broad – near-null QK (top eigenvalue 0.39) with a mild key-token preference; OV reads the position subspace, same output as L0H4.
- L0H1: local – purely positional QK with rotation phases about 58°, 130° and 180°, probably 2–3 characters back; copies token identity (token-subspace 0.83).
- L0H2: local – positional QK is symmetric and positive (real eigenvalues 0.72 and 0.43, q·k cosine +0.75), so it attends to itself and the last few characters with a token preference; OV reads tokens (0.57).
- L0H3: broad – positional QK prefers non-nearby positions (negative q·k cosine) plus a token-class key preference; OV carries position (0.29) and token (0.27).
- L0H4: broad – QK about 0, so uniform over all earlier positions; averages position (sink / distance-from-start signal for layer-1 keys).
- L0H5: previous – sharp positional QK with rotation eigenpairs at about 30–80°; flat token-copy OV; it is the key source for the induction heads.
- L1H0: broad – keys read the uniform-head / position features (K-composition 0.39) and the sink dims; weakest of layer 1.
- L1H1: broad – key mostly reads the L0H4 position average (A4 54% of key norm) and position; avoids same-token keys (−0.65).
- L1H2: broad – same pattern (A4 52%, same-token −0.63).
- L1H3: broad – same pattern (A4 56%, −0.59).
- L1H4: broad – same pattern (A4 55%, −0.64).
- L1H5: broad – same pattern (A4 48%, −0.62).
- L2H0: unclear – high-rank content QK, key bias on sink dims.
- L2H1: copy – current token × L0H5 output, eigenvalue positivity +0.88; OV matches the copy heads.
- L2H2: unclear – anti-induction (−0.64), largest QK in layer 2.
- L2H3: unclear – high-rank content QK, sink-keyed.
- L2H4: unclear – same.
- L2H5: unclear – same.
- L3H0: copy (weaker) – positivity +0.48; OV cosine 0.18 and 0.22 with L3H1 and L3H5.
- L3H1: copy – positivity +0.84; writes 27% into the readout; OV-to-readout norm 14.7.
- L3H2: unclear – no induction signature.
- L3H3: broad – smallest QK (norm 8.4, top singular value 2.1) with a large OV; averages context into the logits.
- L3H4: unclear – no induction signature.
- L3H5: copy – positivity +0.89; whole QK is "match-same" (+0.90); readout 27%; shares its OV with L3H1 (0.53).

**Reasoning**
- **Order.** Sharp fixed-offset heads that move token identity, plus a previous-token → induction → copy-to-logits circuit, only pay off if character order is real. In shuffled lines every position in a line is exchangeable, which would favour broad within-line averaging and make token-matching induction useless. So the text is as is.
- **Romaji is unlikely.** The readout has about 27 active dimensions, so all 28 characters are used. Hepburn romaji effectively lacks l, q and x (and mostly v and lone c), which would give about 22–24 dimensions.
- **Python versus English.** This is weakly determined. The model spends four heads, including the two strongest final-layer writers, on induction/copy, and has several heads that track positions and token-class positions (L0H0, L0H3, L0H4). Both fit short, highly repetitive code lines with repeated identifiers, `self`, and line/indentation structure better than Wikipedia prose. But English models also form induction heads, so this is a judgement call.

corpus: python
order: as is
probabilities: python=0.55 romaji=0.07 english=0.38; as is=0.87 shuffled=0.13
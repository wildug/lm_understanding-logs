**Observations:**
- **Two positional, token-copying heads in layer 0.** L0H1 and L0H5 have the largest layer-0 QK matrices (‖QK‖ 32.5 and 46.3; with ln1_w folded in, 7.0 and 7.8, against 0.07 to 1.9 for the other layer-0 heads).
  - I split the layer-0 input space into a token subspace T (27 dimensions) and a positional subspace P (40 dimensions).
  - 82% (L0H1) and 89% (L0H5) of their QK energy is position×position.
  - 88% and 86% of their W_v energy lies in T. So the query/key read position and the value reads the character.
  - Both QKs have their strongest rotation in the same plane (overlap 0.95): eigenvalues 3.27∠±58° and 2.75∠±53°. That is a fixed relative offset.
- **The 27-dimensional token subspace.** The stacked W_v of L0H1 and L0H5 has 27 non-positional singular directions (3.02 … 1.73, then 1.50, 1.42, 1.35).
  - Each is read 3–5× more than a random direction by W_fc.0, 3–13× by the content heads L0H2/L0H3, and only about 1× by L0H5's positional QK.
  - The 28th direction (1.11) is positional (27× by L0H1's QK).
  - So about 28 characters are in regular use: all letters plus space and newline.
- **Uniform head.** L0H4 has QK singular values of at most 0.036 after folding, so it attends evenly. Its OV is rank 2–3 (18.8 and 15.4 unfolded) and reads positional directions (P share 0.88 and 0.85).
  - It writes a few outlier coordinates (273, 21, 123, 307).
  - Every layer-1 key reads this output (K-composition 0.39–0.55, baseline about 0.05). That looks like a coarse position or attention-sink feature.
- **Layer-1 values carry L0H5's output.** Layer-1 values read L0H5's output at 0.19–0.31 of their energy (random 0.04).
- **Induction test.** I computed eigen-positivity of QK(later head)·OV(L0H5): query token matched against the token L0H5 copied into the key position. Random matrices give about 0.
  - Strong results: L2H1 +0.78 (top-20 eigenvalues +0.86), L3H1 +0.70 (+0.84), L3H5 +0.75 (+0.89). L3H0 is weaker at +0.32 (+0.42).
  - Two-character matching (key reads L1 head output on top of L0H5) gives, for L2H1/L3H1/L3H5: +0.92/+0.88/+0.94 through L1H3 and +0.78/+0.62/+0.83 through L1H4.
- **Content heads.** L0H2 and L0H3 have token×token QK with negative eigenvalues (−0.58, −0.42), so they attend to characters different from the current one. L0H3's key strongly selects one token direction (singular values 5.7, then 3.7).
- **Late broad heads.** Layer-2/3 QKs have flat, high-rank spectra and hardly use the raw positional planes (≤0.25 against 2.75 in layer 0). L3H3 has a small QK (8.4 folded) and the largest OV (48.7).

**Heads:**
- L0H0: broad – near-uniform (folded QK 0.91); weak preference for two token types; copies positions into the same outlier dimensions as L0H4.
- L0H1: previous – QK 82% positional, rotation 3.27∠58° in the shared plane; V 88% token.
- L0H2: local – content head (attends to different characters) with a self/nearby positional component (positive-definite in the main plane).
- L0H3: local – key selects one character class (5.7) plus positional terms (−I in the main plane, i.e. a few characters back).
- L0H4: broad – QK ≈ 0, uniform average of positional information.
- L0H5: previous – QK 89% positional (2.75∠53°, same plane as L0H1); V 86% token; it is the head the copy heads compose with.
- L1H0: broad – keys driven by L0H4's position code; negative composition with the two-character copy circuit.
- L1H1: previous – moves L0H5's output on; supports two-character matching (+0.71/+0.31/+0.65).
- L1H2: local – keys use the position code; weaker support for the circuit (+0.53/−0.24/+0.48).
- L1H3: previous – values read L0H5's output; strongest provider of the "character two back" for copying (+0.92/+0.88/+0.94).
- L1H4: previous – the same role, slightly weaker (+0.78/+0.62/+0.83).
- L1H5: local – keys use the position code; moderate support (+0.57/+0.31/+0.33).
- L2H0: broad – flat QK, only position-code matching (+0.40).
- L2H1: copy – query token matched to key's previous character (+0.78/+0.86) and two-character match (+0.92).
- L2H2: unclear – avoids the standard copy match (−0.54) but matches previous characters (+0.85).
- L2H3: broad – flat high-rank QK, position-code matching (+0.93), no copy term.
- L2H4: broad – flat QK, position-code matching (+0.74).
- L2H5: broad – flat QK, position-code matching (+0.85).
- L3H0: copy – weaker match with L0H5 (+0.32/+0.42).
- L3H1: copy – +0.70/+0.84; two-character match +0.88.
- L3H2: broad – flat QK, no copy term.
- L3H3: broad – smallest late QK, largest OV.
- L3H4: broad – flat QK, no copy term.
- L3H5: copy – +0.75/+0.89; two-character match +0.94.

**Reasoning:**
- **Order: as is.**
  - Shuffling characters within lines makes the immediately preceding character uninformative and removes repeated sequences. Neither of the two sharp previous-character heads, which copy the character's identity, would then pay off.
  - Nor would a set of copy heads matching "my character" to "the character before the key", built on layer-1 heads that add a second character of context.
  - This network has all of these, which only pays off on ordered text.
- **Corpus: probably not romaji.**
  - Hepburn romaji uses only about 22 letters plus space and newline (no l, q, v, x), so about 24 tokens.
  - The layer-0 weights show 27 well-used token directions. Even the weakest are read heavily by MLP0 and by L0H2, so they are not rare-token leftovers.
  - That points to the full 28-character alphabet: English or Python.
- **Python vs English: weak evidence.**
  - A large share of the network is devoted to exact copying: three strong copy heads using two-character matching, supported by three layer-1 previous-character heads.
  - That fits code, where identifiers and keywords repeat within 128 characters, better than Wikipedia prose. English would also produce some induction heads, though.
  - I found no clean label-free sign of indentation, so English remains quite possible.

corpus: python
order: as is
probabilities: python=0.50 romaji=0.07 english=0.43; as is=0.95 shuffled=0.05
**Observations**

- **Layer 0 has one sharp positional head and four weak "broad" heads.**
  - Effective QK norms (with LayerNorm weights, ‖·‖F) are: L0H2 = 32.6, L0H3 = 3.2, and L0H0/1/4/5 = 0.44 / 0.24 / 0.85 / 0.62.
  - L0H2's QK is high-rank: singular values are 11.3, 10.2, 9.7, 9.65, 9.3, …
  - It behaves like a rotation. Its eigenvalues are complex pairs: |8.25| at ±52°, |7.7| at ±104°, |7.5| at ±69°, |6.8| at ±157°.
  - Its query and key sides read the same subspace (20 principal cosines ≥ 0.9).
  - Its OV spectrum is flat and wide (0.79, 0.72, 0.68 … still ≥ 0.2 at about index 25). That means it moves about 25 dimensions, roughly a character's identity.
- **The four weak layer-0 heads all do the same job.**
  - They have rank-about-3 OVs (e.g. 8.07, 3.33, 2.1 and 8.33, 3.61, 1.68).
  - They all read one 3-dimensional subspace (union singular values 1.98, 1.96, 1.92, then 0.42) and write one 3-dimensional subspace.
  - The subspace they read contains L0H2's top QK plane (cosines 0.97, 0.91), where L0H2 rotates by 52°. So it is positional.
  - Their own QKs read position on the query side (82–92% of the norm).
  - Their output is read by the keys of every later head. K-composition is about 0.50 for all L1 heads, about 0.30 for L2 and 0.04–0.25 for L3; random is about 0.03–0.05.
  - In L1, 80% of each head's key reads this output, with a rotation block whose eigenvalues are 0.7 ± 1.7j (about 67°).
- **L3H1 is an induction/copy head.**
  - Its QK is strongly positive (sum of real parts / sum of absolute eigenvalues = 0.85; trace/‖·‖F = 3.44).
  - QK(L3H1)·OV(L0H2), "query = current character, key = character before", gives a positivity score of +0.84. This product is about 0 or negative for every other later head.
  - It also matches context carried by L1H3 (+0.73) and L2H1 (+0.71).
  - Its OV is large (‖·‖F = 40.9), and 47% of it lands in the output/logit subspace (random would be 7.6%). The other layer-3 heads put only 10–15% there.
- **The output subspace shows how many characters are used.**
  - W_proj.3's singular values are 26.3; then 20.7 … 11.6 (21 values); 10.4; 8.35, 8.06, 7.91, 7.46, 7.17; then 5.8, 4.1 and a bulk of about 3.
  - Directions 0 and 28–31 sit on a few outlier coordinates (103, 249, 226, 222, 78, 360, 72, 327; participation 5–10). These coordinates also carry the extreme LayerNorm values (ln2_w ≈ 0, ln1_b up to ±1.5). So they are normalisation directions, not characters.
  - Directions 1–27 are spread out (participation over 100).
  - With the outlier coordinates removed, exactly 28 singular values remain (20.0 down to 6.85), then a sharp drop to 2.9 (ratio 0.42). L3H1's output inside this space also has about 28–29 strong dimensions, then 2.5 drops to 0.7.
  - So about 27–28 output dimensions are in use, which means essentially all 28 characters. They form about 22 strong directions plus a flat weak group of 5 (8.35–7.17).

**Heads**

- L0H0: broad – tiny QK (‖·‖F 0.44); weight depends on query position; copies a 3-dimensional positional code into the subspace that later keys read.
- L0H1: broad – same pattern (QK 0.24, OV 5.66/3.83/1.06).
- L0H2: previous – large, high-rank QK that rotates in the positional subspace, so it attends at a fixed small offset; about 25-dimensional character-moving OV; its output is what the copy head's keys match against.
- L0H3: local – moderate QK, dominated by one positive real eigenvalue (2.09); uses L0H2's positional plane at a smaller angle (−24° vs −53°).
- L0H4: broad – same as L0H0 (QK 0.85; rank-3 OV into the shared positional subspace).
- L0H5: broad – same (QK 0.62; OV 8.33/3.61).
- L1H0: local – 80% of the key comes from the layer-0 positional code; rotation of about 67° there, meaning a fixed short offset.
- L1H1: local – same structure (O-block eigenvalues 0.72 ± 1.68j).
- L1H2: local – same (0.71 ± 2.0j); weak induction-like match with L0H2 (+0.30).
- L1H3: local – same; its output is matched by L3H1's keys (+0.73), so it likely carries recent-context information.
- L1H4: local – same (0.71 ± 1.76j).
- L1H5: local – same (0.72 ± 1.78j).
- L2H0: unclear – high-rank flat QK; 31% of the key from the positional code (about 77° rotation), so probably content plus short-range position.
- L2H1: local – weak positional key (22%); its output is matched by L3H1's keys (+0.71), consistent with supplying preceding-context features.
- L2H2: unclear – content-heavy high-rank QK with some positional key (44%).
- L2H3: unclear – same pattern as L2H0.
- L2H4: unclear – same.
- L2H5: unclear – same.
- L3H0: unclear – positive "same-state" QK (positivity 0.61); output goes mostly into normalisation directions rather than characters.
- L3H1: copy – induction head; evidence above.
- L3H2: unclear – some positional key (27%); output goes to normalisation directions.
- L3H3: unclear – same as L3H2.
- L3H4: unclear – same.
- L3H5: broad – small, flat QK (‖·‖F 6.7) but the largest OV (45.4), written mainly into normalisation directions; acts as a context-wide confidence control.

**Reasoning**

- **Order:** a sharp previous-character head that moves character identity, plus a later head whose keys match "the character before" against the current character, only pays off if order inside lines is preserved. In shuffled lines every earlier character in the line is interchangeable. So: as is.
- **Not romaji:** the model writes about 27–28 well-separated character directions, so all 28 characters carry real probability mass. Hepburn romaji uses about 24 symbols; it has no l, q or x, and v is extremely rare. Characters that rare could not produce weak directions at 70–80% of the strength of common ones.
- **English over Python:** the 22 strong + 5 weak split fits English well. English has four very rare letters (j, q, x, z at about 0.1%) and newline is rare in Wikipedia. Python code has frequent newlines and only about three rare letters (q, j, z). Python's heavy repetition of identifiers would also likely produce more than one induction head; here there is just L3H1. This part of the argument is weaker than the other two.

corpus: english
order: as is
probabilities: python=0.30 romaji=0.13 english=0.57; as is=0.92 shuffled=0.08
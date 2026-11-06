**Observations:**
- **Layer 0 has one strong positional offset head.** L0H3 has the largest layer-0 QK (|Q|=5.15, |K|=6.35). Its QK eigenvalues are almost all complex pairs (1.53@±44°, 1.13@±39°, 1.09@±46°, 1.07@±51°, 1.05@±61°, 0.94@±84°…), which is the signature of a fixed relative position offset. Its Q/K read the character directions less than a random direction would (0.3–0.7×). Its OV copies about 18–25 character directions (singular values 1.13…0.53).
- **That copied previous character is used heavily.** The top input directions of the layer-0 MLP lie 18–35% in L0H3's output space, i.e. it builds (current, previous) character features.
- **There is one clear induction head, L3H3.** In the induction test (query's current character against the key's previous character, via L0H3), L3H3 scores +0.64; no other head is near it. Its QK is positive-definite (trace 46.6, eigenvalues near 0°).
- **L0H0 is a weaker positional head.** It uses the same dominant positional plane P, with a rotation of about 37° that is not uniform, and has a rank of about 10.
- **Four layer-0 heads are nearly uniform averagers.** L0H1, H2, H4 and H5 have tiny QK (top singular values 1.2, 0.82, 0.64, 0.26). Their V reads the positional plane P (46–72% of V energy) and their OV has rank about 2 (L0H5: 16.3, 8.8). That output feeds the keys of 16 of the 18 later heads at 12–89× random, through a large query-bias term (key preference about 45–78 in layer 1).
- **Layers 1–3 do not read position on the query side.** Their queries read the layer-0 positional directions at about 0.9× random.
- **Layer-1 heads all look alike and avoid the current character.** Their character-to-character QK is negative (−0.41 to −0.50), and every head in layers 1–3 has strongly negative OV eigenvalues.
- **The character subspace is exactly 25-dimensional.** The layer-0 MLP read with attention outputs projected out shows 25 directions that both value heads read at 2–3× random. There is a sharp drop to about 1× at direction 26, it is robust across thresholds, and there is no weak tail.
- **The output side shows about 24 logit-like directions.** The last MLP's output (W_proj.3) has 24 large directions before the biggest gap (8.2 → 6.4). The few below that gap look shared/generic: all layer-3 heads write strongly into them, and they align with W_o.3's dominant output direction.

**Heads:**
- L0H0: local. Positional QK in plane P with a ~37° rotation that is not uniform; rank-~10 copy of nearby characters.
- L0H1: broad. Near-zero rank-1 QK; averages the positional plane P; OV rank 2.
- L0H2: broad. Same pattern (QK 0.82; OV 2.64/1.36).
- L0H3: previous. Many-plane positional rotation; its output is read by the layer-0 MLP and is the previous-character input of the L3H3 induction head.
- L0H4: broad. Tiny QK (0.64); same averaging output space as H1/H2.
- L0H5: broad. QK ≈ 0 (uniform); OV 16.3/8.8 positional summary that later keys read at 61–89×.
- L1H0: broad. Content keys plus the large averaged-position bias; avoids the current character (−0.50); no query-side position.
- L1H1: broad. Same pattern (−0.46).
- L1H2: broad. Same pattern (−0.41).
- L1H3: broad. Same pattern (−0.46).
- L1H4: broad. Same, and also avoids the previous character (−0.51).
- L1H5: broad. Same pattern (−0.50).
- L2H0: broad. Key bias from the averaged position (52×); weak avoidance of the current character; top QK pair ±75°.
- L2H1: broad. Similar (37×).
- L2H2: broad. Similar (37×).
- L2H3: unclear. Weakest QK (top eigenvalue 0.97); little structure.
- L2H4: broad. Similar (43×); slight induction score (+0.16).
- L2H5: broad. Similar (37×).
- L3H0: unclear. Matches two-characters-back context at key and query (+0.27); positional pair at ±81°.
- L3H1: unclear. Small QK; mild context matching.
- L3H2: unclear. Two-back context matching (+0.17); pair at ±77°.
- L3H3: copy. Current character matches the key's previous character (+0.50); induction score +0.64; large, high-rank OV writing into the output directions.
- L3H4: broad. Near-uniform QK (top 0.32) with the largest OV (21, 17.7…).
- L3H5: unclear. Two-back context matching (+0.26); pair at ±82°.

**Reasoning:**
- **Order: as is.** A sharp previous-character head, MLP features combining current and previous character, and a previous-token-based induction head are only useful if character order inside a line carries information. With shuffled lines, the next character depends only on the bag of characters in the line and the position in the line, so these structures would be useless.
- **Corpus: probably romaji.** The model distinguishes only about 25 characters, on the input side (25 dimensions, sharp cutoff, no weak rare-letter tail) and on the output side (about 24 logit-like directions). English and Python use all 28 symbols, including rare-but-present j, q, x, z. Hepburn romaji never uses l, q or x, which leaves about 25 symbols (22–23 letters plus space and newline).
- **Against Python specifically.** Python would also favour strong, early copying and column-precise position tracking for indentation. Here there is only one late copy head and no query-side positional reading in layers 1–3.
- **Caveat.** The count could also fit English or Python if the model folded its rare letters into the common directions, so this is a lean, not a proof.

corpus: romaji
order: as is
probabilities: python=0.18 romaji=0.50 english=0.32; as is=0.87 shuffled=0.13
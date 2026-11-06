**Observations:**
- **Layer 0 splits into two kinds of heads.**
  - L0H0 and L0H3 move token identity. Their OV spectra are flat and high-rank: L0H3 OV singular values are 1.13, 0.96, 0.95, … 0.53, with about 18 strong directions; L0H0 has 0.96, 0.90, 0.82, ….
  - L0H1, L0H2, L0H4 and L0H5 have tiny QK (Frobenius norm 1.3, 0.9, 0.7 and 0.3) and nearly rank-2 OV. L0H5's OV is very large (singular values 16.3, 8.8, 2.8).
  - The value inputs of these four heads read the same three directions (pairwise overlap 0.94–0.98). The first-layer MLP does not read those directions (fraction 0.007, the random level). The positional QK directions of L0H0/L0H3 lie in the same space (overlap 0.96, 0.93, 0.79). So these four heads read position.
  - Their keys read one content direction (first-layer MLP reads it at about 2× average), and their queries read position. They all write into the same 2–3-dimensional subspace, which I call S. My reading is that S records where a particular, fairly sparse character class sits.
- **L0H3 is a sharp positional head.** Restricted to about 24 positional directions, its QK has complex eigenvalue pairs of size 1.0–1.5 with phases of ±33° to ±61°. That is a consistent rotation spread over many planes, which is the usual form of a previous-character head. L0H0's QK is dominated by one low-phase pair (size 0.64, phase ±19°), and most other components are negative (cos(q,k) about −0.5).
- **Layers 1–2 attend mainly through S.** Their keys K-compose with the four position-reading layer-0 heads at 0.18–0.51, against a random baseline of about 0.05.
  - The S–S part of their QK is a rotation with an antisymmetric/symmetric ratio of about 2. In layer-0 positional coordinates it is roughly [[188, −439], [664, 152]]. That implies relative-offset attention keyed to S.
  - About half of each layer-1 key reads positional or S directions (0.45–0.51), against about 0.10 on the query side.
  - Their content-to-content QK is negative-definite (eigenvalue positivity about −0.8), so they avoid keys showing the same character.
  - Their values read L0H3's output (4–5×) and the first-layer MLP output (3.5–4×).
- **There is one induction circuit, and only one.**
  - For L3H3, I used a query reading current-character content and a key reading content moved by L0H3. That pairing gives a matrix 6.6× the random baseline, with eigenvalue positivity +0.92 and trace +3.3. L3H3's value reads content at 2.2×, and its OV is large (37.5).
  - A full scan over all head pairs found no other pair above 2× with positivity above 0.3.
- **The token-content subspace is about 26–27-dimensional.** I stacked the content-reading weights of layer 0 (values of L0H0/L0H3 and the first-layer MLP) with positional and attention-output directions removed. The spectrum has a consistent knee after index 25–26. That fits about 28 used symbols rather than the roughly 24 of Hepburn romaji, which has no l, q, v or x.

**Heads:**
- L0H0: broad — moves content with a high-rank OV; its positional kernel is one low-frequency pair plus negative components that avoid nearby positions.
- L0H1: broad — tiny QK (1.3); query reads position, key reads a sparse character class; value reads position and writes S.
- L0H2: broad — same pattern as L0H1 (QK 0.8).
- L0H3: previous — sharp rotational positional kernel (pairs at ±33–61° across about 12 planes); moves about 18 token dimensions; it is the previous-character source for the L3H3 induction head.
- L0H4: broad — same pattern as L0H1 (QK 0.7).
- L0H5: broad — rank-1 QK of only 0.26 (nearly uniform, except a key preference for one character class); huge OV (16.3) writing S.
- L1H0: local — S-rotational relative attention, key 45% positional, avoids the same character; value gathers L0H3 and first-layer MLP content.
- L1H1: local — same as L1H0.
- L1H2: local — same as L1H0.
- L1H3: local — same as L1H0.
- L1H4: local — same pattern but weaker (S block 1.85).
- L1H5: local — same as L1H0.
- L2H0: local — S-rotational, key 29% positional.
- L2H1: unclear — S rotation present, but keys mostly content (15% positional).
- L2H2: unclear — similar to L2H1.
- L2H3: broad — weak S and positional structure (S block 1.26).
- L2H4: local — strongest S block in the layer (3.45).
- L2H5: unclear — S rotation present, keys mostly content.
- L3H0: unclear — positive self-matching on content (trace/|QK| 1.07); little positional reading.
- L3H1: broad — weak QK (9.7); value reads layer-2 MLP output.
- L3H2: broad — weak, mostly content QK.
- L3H3: copy — induction: current character matched against L0H3's previous-character output (6.6×, +0.92); value reads content; large OV (37.5).
- L3H4: broad — QK only 5.0 with the largest OV (49); value reads layer-2 MLP output.
- L3H5: broad — weak, mostly content QK.

**Reasoning:**
- **Order.** A sharp, many-plane previous-character head that feeds a clean induction head (positive matching of current character against previous character) only pays off when character order is real. In shuffled lines, copying "what followed this character before" carries no information. A shuffled model would also not need a high-resolution positional kernel like L0H3's.
- **Ruling out romaji.** The content subspace of about 27 dimensions points to a 28-symbol corpus (English or Python) rather than romaji.
- **Python over English, but weakly.**
  - The model's biggest investment is S plus raw position: four layer-0 heads, the largest OV in the layer, and 12 heads in layers 1–2 attending by offsets relative to a sparse character class. That fits tracking the last newline and the column, which Python's preserved indentation runs require.
  - S comes from averaging a high-frequency positional code, so it only stays informative if the tracked character is sparse but present in most windows. Newlines in Python (about 3–4 per 128 characters) fit that much better than newlines in Wikipedia paragraphs.
  - Against Python: only one induction head, and it is in the last layer. For code I would expect more and earlier ones, so English remains a real possibility.

**corpus:** python
**order:** as is
**probabilities:** python=0.50 romaji=0.18 english=0.32; as is=0.78 shuffled=0.22
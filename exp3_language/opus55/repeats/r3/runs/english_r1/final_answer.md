**Observations:**

- **Most layer‑0 heads have almost no query‑key structure but a large output.** L0H0, H1, H4 and H5 have top QK singular values of 0.41, 0.20, 0.71 and 0.61, against 11.3 for L0H2. Their OV maps are large and low rank (8.07/3.33, 5.66/3.83, 3.40/1.64, 8.33/3.61), and write almost only into a few outlier dimensions (222, 78, 360, 72, 103, 254, 25). Their values read the positional subspace (60–76% of energy), not tokens.
- **Those outlier dimensions act as an attention sink for layers 1–3.** The same dimensions have very large ln1_b.1 entries (222: −1.47, 360: +1.15, 254: +1.07, 25: −0.90). L1 keys read them at 52–61% of energy. The query bias gives a query‑independent key preference, 80–91% along them, with norm 1.4–2.6 in L1 and 0.7–1.7 in L2.
- **L0H2 is a sharp positional head that copies the token identity.**
  - Its QK is high rank: 14 singular values between 5.8 and 11.3.
  - Its eigenvalues come in complex pairs at 52°, 104°, 157° (harmonics), 69°, 180° and 32°. That means a relative offset, not self‑attention, which would sit at phase 0.
  - Query and key read the same subspace A (82% and 86% of energy). MLP0 ignores A (0.020 against a random 0.052), so A is position.
  - Its OV is flat (0.79, 0.72, 0.68 …; about 19 strong values plus 3 medium) and reads a different subspace T, which is the token identity. T's overlap with A is about 0.1.
  - Its output X is read by MLP0 (0.113), MLP1 (0.136), L1 queries (0.17–0.25) and L1 values (0.22–0.45).
- **L3H1 is an induction head reading L0H2's output.** The eigenvalues of QK(L3H1)·OV(L0H2) are 94% real‑positive. The largest magnitudes are 0.41, 0.41 and 0.34, and 17 eigenvalues lie within ±22°. Every other head is between −0.24 and +0.34 with smaller magnitudes. Its OV puts 45% of its energy into the logit subspace, in about 27 flat directions (7.5 → 2.6).
- **No other head in layers 1–3 is a relative‑position head.** Their QK in L0H2's positional planes is ≤0.03, against about 1.0 for L0H2.
  - L1 token‑token QK is clearly negative (eigenvalue real fraction −0.82 to −0.92).
  - Composition between later heads is near the random baseline.
  - OV eigenvalues in L1–L3 are mostly negative.
- **The last MLP's output covers all 28 symbols, with a rare group of five.** W_proj.3 has 27 dense, non‑outlier directions: 22 strong (20.7 → 10.4) and 5 medium (8.4, 8.1, 7.9, 7.5, 7.2). Above that sit outlier directions (26.3, 5.8, 4.1), with noise at about 3. 27 is 28 − 1, so all 28 symbols are actively predicted, about 23 of them common and 5 rare. On the input side, L0H2's token copy (positional part removed) gives the same picture: 22 strong directions, then a gap.

**Heads:**
- L0H0: broad — near‑uniform attention (QK top singular value 0.41); rank‑3 OV (8.07) averages position into outlier dims 222/78/360, building the attention sink.
- L0H1: broad — QK top singular value 0.20; OV 5.66/3.83 into dims 222/78.
- L0H2: previous — sharp, high‑rank positional QK with nonzero phases (52°, 104°, 157° …); flat token‑copy OV feeding MLP0, MLP1 and the L3H1 induction key.
- L0H3: local — moderate positional QK (2.87); dominant real eigenvalue 0.26 at 0°, and 24° in L0H2's 52° plane, so between self and previous; weak OV (1.03).
- L0H4: broad — QK 0.71; low‑rank OV (3.4) into the sink dims.
- L0H5: broad — QK 0.61; OV 8.33 into dims 222/78/72.
- L1H0: broad — keys driven by the sink direction (preference 1.36); avoids keys with its own token (−0.87); no positional read; values read L0H2's output.
- L1H1: broad — same pattern (sink 2.29, same‑token −0.89).
- L1H2: broad — same pattern (sink 2.59, same‑token −0.92); weak match of its previous token to the key's token (+0.24).
- L1H3: broad — same pattern (sink 2.35); its values read the previous‑token output most strongly (0.45).
- L1H4: broad — same pattern (sink 2.29, same‑token −0.92).
- L1H5: broad — same pattern (sink 1.75, same‑token −0.82).
- L2H0: broad — sink‑gated (1.70); no positional or induction structure.
- L2H1: broad — weak sink (0.75); mild match of its previous token to the key's token (1.30).
- L2H2: broad — weak sink (0.76); content‑only QK.
- L2H3: broad — sink 1.46; no positional structure.
- L2H4: broad — sink 1.58; no positional structure.
- L2H5: broad — sink 1.51; no positional structure.
- L3H0: local (weak) — positive same‑content matching (token‑token 1.07, previous‑previous 1.01); positional self‑similarity (1.49); no induction (−0.33); almost no sink.
- L3H1: copy — K‑composes with L0H2 (94% positive eigenvalues, 0.41); OV writes 45% into the logit space.
- L3H2: broad — weak content QK; moderate sink (60% along the sink direction); OV 9.1.
- L3H3: broad — similar to L3H2 (sink 67%).
- L3H4: broad — similar (sink 53%).
- L3H5: broad — smallest QK (2.08), negligible key preference so near‑uniform; the largest OV (16.9), dominated by one logit direction (10.25).

**Reasoning:**
- **Order.** A sharp previous‑token head whose copied token feeds the bigram features in MLP0/MLP1, plus an induction head that K‑composes with it, only pays off when character order is real. In within‑line‑shuffled text all characters of a line are exchangeable, so the useful heads would be token‑averaging heads over the line. Here the layer‑0 broad heads carry no token content, only position and sink signals. So: as is.
- **Corpus.** All 28 symbols have trained output directions, split into about 22–23 common and 5 similarly rare ones.
  - English fits well: space plus 22 frequent letters, and x, j, q, z plus newline (or k) as the rare group.
  - Hepburn romaji almost never uses l, q, v or x. It should show about 23 output directions with no well‑trained, uniform rare group.
  - Python uses nearly every letter, plus newline, often; only j, q and z are rare, so it should give about 24 strong and 3 weak.
  - Python would also call for indentation and column machinery and earlier, stronger induction. This model has positional heads only in layer 0 and a single induction head, in the last layer.
- The corpus evidence is indirect and only moderately strong.

**corpus:** english
**order:** as is
**probabilities:** python=0.2 romaji=0.28 english=0.52; as is=0.9 shuffled=0.1
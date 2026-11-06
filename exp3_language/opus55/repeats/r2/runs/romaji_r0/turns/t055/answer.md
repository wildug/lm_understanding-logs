**Observations:**
- **Massive-dimension machinery.** Residual dims 21, 39, 58, 99, 184 and 383 behave as "massive" dims:
  - LN biases are large there: ln1_b.1[39] = −1.57, [58] = +1.37, [99] = −1.34; ln1_b.2[99] = −1.66.
  - ln1_w.1[21] = 1.085 is the maximum, while ln2_w.1[21] = 0.002, so the MLP ignores dim 21.
  - Every later W_k reads dim 21 hardest (column norms 11.5, 10.2 and 4.8 in L1, L2 and L3, against a median of about 1).
  - The constant query part gives a key bias of about +3.6·z₂₁ in L1 heads, roughly 45–50 % of L1's QK energy. Dim 21 is written by L0H5, whose QK is almost zero (top singular value 0.03), and by L0H1/2/4 (QK about 0.1). These heads average a positional plane through their values, so this is an attention-sink / start-of-window signal.
- **L0H3 is a positional head with a token value.** Its QK is high-rank and flat (singular values 1.11, 1.09, 1.07 …).
  - Its q and k subspaces coincide (16 cosines ≥ 0.86).
  - 74 % of the QK energy is positional, and the eigenvalues come in rotation pairs at ±34–84°.
  - Its V reads a different, token subspace: 99 % of its top value-input directions lie there.
- **L3H3 is an induction head.** Its QK composed with L0H3's OV (key reads "previous character", query reads "current character") has trace/Σ|eig| = +0.92 on the token subspace; all other heads are ≤ 0.26.
  - Its key side also reads L1/L2 outputs (0.14 and 0.20).
  - It writes 32 % of its output into the readout space, against 13–20 % for the other L3 heads.
- **Readout dimension count.** W_proj.3 singular values are 28.5, then 22.2 … 8.2, then 6.4, 5.8, 4.6, 4.6, then a bulk at about 3.8.
  - Measured by participation ratio: the 28.5 direction is concentrated on massive coordinates (12). Exactly 23 directions after it are generic, dense directions (90–161). The next four are concentrated again (41, 13, 27, 7), loading on dims 21, 39, 90, 53, 5 and 214, so they are scale/sink machinery, not letters.
  - The L3H3 copy map spans exactly the same 23 dimensions. Its singular values run 6.3 … 2.43 and then drop to 1.6 and 1.5, which is noise level.
  - So the model reads out about 24 characters (23 = 24 − 1).
- **Relative-position estimates.** I took L0H3's rotation planes as offset 1. Measured against them, L1 heads sit at about 90–110°, which means about 2 back. L2 heads sit at 72–86°, about 1.5–2 back. L3H0 and L3H5 sit at offset 0–1.
  - L1 heads also strongly avoid their own token (direct token–token QK trace −0.7 to −0.85).
- **L3H4 is broad.** It has the smallest later-layer QK (‖B‖ = 0.62) and the largest OV (49).

**Heads:**
- L0H0: local. Positional QK in L0H3's main plane at 37° (about offset 0–1) but 2.7× weaker; value reads tokens.
- L0H1: broad. Weak, rank-1 positional QK (0.15); value averages position; feeds the sink dims.
- L0H2: broad. Same pattern as L0H1 (QK 0.10).
- L0H3: previous. Sharp positional rotation QK; value reads token identity; source of the induction K-composition.
- L0H4: broad. Same pattern as L0H1 (QK 0.08).
- L0H5: broad. QK ≈ 0, so near-uniform; huge low-rank OV into dims 21/39/58/99.
- L1H0: local. About 2 back, avoids its own token, strong sink key bias.
- L1H1: local. About 1–2 back, avoids its own token, sink.
- L1H2: local. About 2–3 back, avoids position i−1 and its own token, sink.
- L1H3: local. About 1–2 back, sink.
- L1H4: local. About 3 back; strongly avoids i−1 (Q-composition −0.87) and itself.
- L1H5: local. About 2 back, sink.
- L2H0: local. About 2 back, avoids itself and i−1, sink.
- L2H1: local. About 1–2 back.
- L2H2: local. About 1 back, weak.
- L2H3: unclear. Weak positional and content structure.
- L2H4: local. About 2 back, with a weak induction-like K-composition (0.26).
- L2H5: local. About 0–1 back.
- L3H0: previous. Positional peak at offset 0–1; matches the query's previous character.
- L3H1: broad. Weak, flat QK, large OV, no positional preference.
- L3H2: broad. Same pattern as L3H1.
- L3H3: copy. Induction head that matches through L0H3 and copies into 23 readout directions.
- L3H4: broad. Near-uniform attention, largest OV, writes sink/scale and a few readout directions.
- L3H5: local. Positional peak at 0–1; query reads the previous-character feature.

**Reasoning:**
- **Order.** There is a sharp previous-character head, there are offset-2 heads, and there is an induction head built by K-composition through that previous-character head. All three are useless if the characters inside each line are randomly permuted, so the text was used as is.
- **Corpus.** The token readout and the copy map are both exactly 23-dimensional, with clean cliffs, and no generic weaker readout directions remain beyond them.
  - That fits a 24-character alphabet. Hepburn romaji uses 22 letters (no l, q, v, x) plus space and newline.
  - English and Python use all 28 characters. English has j, x, q and z at roughly 0.1–0.2 %, and Python has q, j and z more often still. Either would show about 27 readout directions, with visible weaker ones for the rare letters.
  - The heads that look back about 2 characters also fit consonant–vowel syllables.
  - Weaknesses: my letter-frequency fits could not separate English from romaji, and the "concentrated vs generic" call on the four extra directions is a judgement. That is why English keeps real probability.

corpus: romaji
order: as is
probabilities: python=0.12 romaji=0.63 english=0.25; as is=0.9 shuffled=0.1
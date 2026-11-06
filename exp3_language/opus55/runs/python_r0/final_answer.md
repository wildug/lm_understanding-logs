**Observations**

- **Training changed the weights a lot.** Layer-0 matrices have std about 0.05–0.07 and layers 1–3 about 0.07–0.11, against 0.02 at initialization. A few residual dimensions (123, 273, 21, 307, 146) carry very large values: ln1_b.1[123] = −1.05 and ln1_b.1[21] = +0.91. These are written mainly by L0H4, L0H0 and L0H3.
- **Two clean positional heads in layer 0.**
  - L0H1 and L0H5 have query·key weights that lie almost entirely in one shared 22-dim subspace (88% and 92% of their norm). Their eigenvalues come in rotation-like complex pairs: L0H5 has 12.5 at ±50°, L0H1 has 16.7 at 180° and 11.2 at ±129°.
  - Their value weights read a different subspace (92–93% of the norm). Q and K overlap it only at chance level (0.19–0.40 vs 0.28).
  - So these heads attend by position and copy the identity of the character they land on.
- **Size of the character subspace.** After removing the positional dimensions, the value weights of L0H1+L0H5 have 27 singular values from 3.01 down to 1.31, then the noise level starts at 0.78. The OV of L0H1 has 23 strong values (4.67 to 1.98), 4 weak ones (1.42, 1.29, 1.11, 0.94), then noise at 0.62. The layer-0 MLP reading that output shows the same 23 + 4 pattern (≥4.1, then 2.7 to 1.5, then 0.8). The 4 weak directions are read by several token heads, so they are characters rather than positions. Together that is about 27 trained character directions, i.e. all 28 symbols in use, about 4 of them rare.
- **Induction circuit.** I compared the query·key weights against random rotations of the character basis and report z-scores. ("Key's 1-back" = the char before the attended position, via L0H5; "2-back" = two before, via L0H1.)

  | Head | current char vs key's 1-back | query's 1-back vs key's 2-back | same-alignment 1-back match |
  |---|---|---|---|
  | L2H1 | 13.4 | 22.0 | 13.9 |
  | L3H5 | 16.6 | 19.2 | 24.7 |
  | L3H1 | 13.2 | 9.2 | 12.4 |

  These offsets only fit if L0H5 is the 1-back head and L0H1 the 2-back head. L2H1 and L3H5 also match the 1-back information passed on by layer-1 heads (z 24 and 26).
- **Layer 1.** Five heads have similar attention weights (cosine 0.5–0.6) but unrelated outputs. Each has a large query-independent key preference (norm 17–25), aligned at 0.91–0.96 with the L0H4/L0H0 outputs, which acts as an attention sink. They match "query's 2-back = key's 1-back" (z 6–8, i.e. one back), and they strongly avoid keys carrying the same character as the query (z −10 to −18).
- **Content heads in layer 0.** L0H0, L0H2 and L0H3 each prefer one character class on the key side; this is rank-1 (2.25 vs 0.38 for L0H0). L0H0's class is also the main previous-character feature of the layer-0 MLP: 10.7% of its live neurons align with it, against 0.6% for a random direction. That fits the space, i.e. word boundaries.
- **Dead neurons.** About 1,000 of the 1,536 layer-0 MLP neurons are effectively dead (row norm about 0.35, against 1.7–2.5 for live ones).
- **Layers 2–3 ignore raw position.** Their weights put only chance-level weight on the raw positional subspace; they get position through earlier heads.

**Heads**
- L0H0: broad – near-uniform, small weights (top singular value 0.71); rank-1 preference for one character class (likely space) at any distance; writes into the large-value dimensions.
- L0H1: local – purely positional, 2 characters back; copies a 27-dim character code; induction heads read it as the key's 2-back.
- L0H2: local – recency bias (positive symmetric positional part, eigenvalues at ±20°) plus content: avoids keys with the query's own character, copies a ~5-dim character code.
- L0H3: broad – prefers distant positions (negative positional part, eigenvalues at 180°) and one character class; writes into the large-value dimensions.
- L0H4: broad – uniform attention (weights' top singular value 0.04); a rank-2 average of positional features that acts as a sink/position signal.
- L0H5: previous – positional weights (92%) and a character-copying value; induction heads compose with it as 1 back.
- L1H0: local – dominated by the sink; prefers keys right after the delimiter class (cosine +0.66).
- L1H1: previous – one-back match z 6.9; sink; avoids the query's own character.
- L1H2: previous – one-back match z 6.3; sink.
- L1H3: previous – one-back match z 6.0; sink.
- L1H4: previous – one-back match z 8.4; sink.
- L1H5: local – the same structure but a weak offset signal (z 2.1).
- L2H0: previous – weak one-back match (z 5.3).
- L2H1: copy – the induction matches in the table above.
- L2H2: previous – "query's 1-back = key's char" z 12.8 and one-back match z 14.4; also matches its own position.
- L2H3: previous – one-back match z 12.5.
- L2H4: unclear – no notable composition.
- L2H5: unclear – no notable composition.
- L3H0: copy – weaker same-context and induction matches (z 6–8).
- L3H1: copy – current char vs key's 1-back z 13.2, query's 1-back vs key's 2-back z 9.2.
- L3H2: unclear.
- L3H3: broad – the smallest, flattest attention weights in layer 3 (norm 8.4).
- L3H4: unclear – faint induction signal (z 3–5).
- L3H5: copy – the strongest copy head: matches the last 3 characters at the same alignment (z 15–25) and at the induction alignment (z 17–19).

**Reasoning**

- **Order.** Sharp heads at fixed offsets of 1 and 2 that copy character identity, plus several induction/copy heads built on them, only pay off if the order within a line is real. In shuffled lines the prefix is only a bag of letters, so a model would rely on averaging, line-bounded heads. So: as is.
- **Not romaji.** Romaji would leave l, q and x (and nearly v) unused, giving only about 23–24 trained character directions. The weights show about 27, so all 26 letters are in use.
- **English over Python (weak).** The 4 clearly weak character directions match English's 4 very rare letters (z, q, x, j, about 0.1% each). Python spreads letters more evenly and has only about 3 rare ones (j, q, z). I also found no head that tracks the last newline, which indentation-heavy code would need; a word-boundary head exists instead. Against this, the strong copy heads would fit Python as well. The English-versus-Python call is the weakest part of this answer.

corpus: english
order: as is
probabilities: python=0.33 romaji=0.17 english=0.50; as is=0.93 shuffled=0.07
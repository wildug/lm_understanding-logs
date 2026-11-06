Observations:
My first attempt at an answer was based on outputs that never actually ran; I threw it away and redid everything from runs 1–36.

- **The weights moved far from initialization**, so the learned structure dominates the noise. For example, W_fc.1 has std 0.104 and W_q.2 has std 0.098, against an initial 0.02.
- **Layer 0 is almost entirely positional.**
  - The position-to-position part of the QK circuit has norm 6.5 for H1 and 7.0 for H5. The token-to-token part is only about 0.2–0.3 in every head.
  - L0H1 and L0H5 share one dominant rotation plane: L0H1 has eigenvalue 3.27 at 58°, L0H5 has 2.75 at 53°, and their overlap in that plane is 0.83.
  - L0H1 also has a strong real negative (Nyquist) eigenvalue, about −2.28. L0H5 also scores negative on that direction (−0.48). This points to an odd offset, most likely 1 for both heads.
  - In the same plane, L0H2's phase is about −10° to +15°, so it attends to itself or the immediately preceding character. L0H3's phase is about +178°, which works out to roughly 3 characters back.
  - L0H4 has essentially zero QK (top singular value 0.04), so it attends uniformly over all previous positions. Its V reads the dominant positional plane, its OV norm is 17.2, and its output acts as a "start of window" code.
  - L0H0 is weak (top singular value 0.71). It has a rank-1 preference for one token type in the keys and writes into the same positional output directions as L0H4 (cosines 0.97 and 0.92).
- **Token alphabet.**
  - The V matrices of L0H1, L0H2, L0H3 and L0H5, with the positional subspace projected out, have exactly 27 strong singular values (3.42 down to 1.83), then a sharp drop to 1.16. The result does not depend on how much of the positional subspace is removed.
  - So all 28 symbols are in real use.
- **Induction circuit.** I measured how well the query's current character matches the key's previous character as carried by L0H5.
  - For L2H1 this composite is positive-definite: positive eigenvalues sum to 4.34 against −0.02 for the negative ones. L3H5 gives 4.41 against −0.02, and L3H1 gives 2.97 against −0.05.
  - L3H0 is weaker (+1.38 against −0.37).
  - L2H2 is the reverse (+0.45 against −3.30). It prefers keys whose character equals the query's previous character (score +0.46).
- **Layer 1.**
  - All six heads read the layer-0 position-code outputs in their keys (0.43–0.71 of key energy, baseline 0.01).
  - Their queries come from the MLP0 output.
  - They avoid keys with the same character as the query: the token-to-token trace is between −0.8 and −5.0.
  - Their V carries the attended character and L0H5's output (0.24–0.46).
  - No head after layer 0 copies positional information: V on the positional subspace is 0.6–1.0 times baseline.

Heads:
- L0H0: broad — weak QK with a single key-token preference and no recency; V reads the positional code.
- L0H1: previous — strong rotational positional QK (3.27 at 58°) plus the Nyquist eigenvalue −2.28; V copies the character (27-dimensional).
- L0H2: local — positional, phase about 0° (itself or the immediately preceding character); V copies the character.
- L0H3: local — weak positional head with phase about 178°, so about 3 back; keys prefer one character class.
- L0H4: broad — QK about 0, so uniform attention over all previous positions; V reads positions (OV norm 17).
- L0H5: previous — shares L0H1's plane (53°) and its Nyquist sign; its output is the key source for the induction heads.
- L1H0: broad — keys read the position code (0.43), avoids the same character, query from MLP0.
- L1H1: broad — same pattern, the strongest of the group (QK top singular value 9.2).
- L1H2: broad — same pattern.
- L1H3: broad — same pattern.
- L1H4: broad — same pattern.
- L1H5: broad — same pattern.
- L2H0: unclear — keys read the position code (0.19); rotational QK.
- L2H1: copy — positive-definite match of current character against the key's previous character via L0H5 (4.34 / −0.02).
- L2H2: unclear — anti-induction: avoids the copy targets and attends to earlier copies of the previous character.
- L2H3: broad — like the layer-1 heads; keys read the position code (0.41).
- L2H4: broad — keys read the position code (0.33).
- L2H5: unclear — weak, no clear sources.
- L3H0: copy (weak) — induction composite 1.38 / −0.37.
- L3H1: copy — induction composite 2.97 / −0.05; queries read L2H1's output.
- L3H2: unclear.
- L3H3: unclear.
- L3H4: unclear — only a weak trace of induction.
- L3H5: copy — induction composite 4.41 / −0.02, plus matching on the surrounding context.

Reasoning:
- **Order.** Two sharp previous-character heads copying the full character identity, fixed-offset local heads (offsets 0 and about 3), and clean induction heads are only useful when character order inside lines is real. Shuffled lines would make all of them pointless. So: as is.
- **Not romaji.** Hepburn romaji uses about 24 symbols. The 27 strong token directions show that all 28 symbols are in substantial use, which rules it out.
- **English versus Python.** This is the weak part.
  - I found no dedicated line or indentation machinery. No later head reads a character's position, and nothing attends sharply to the last newline to compute the column. A Python model would need that for leading-space runs and short lines.
  - What the model does have fits ordinary English character-level modelling: rich local character context, layer-1 heads gathering the surrounding characters, and three to four induction heads.
  - So I lean English, with Python remaining quite possible.

corpus: english
order: as is
probabilities: python=0.39 romaji=0.06 english=0.55; as is=0.93 shuffled=0.07
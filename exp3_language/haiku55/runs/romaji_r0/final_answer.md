**Observations**

- Most QK matrices have a symmetric/antisymmetric split near 0.70, which is the random-matrix baseline, so that split tells us little.
- L0H3 is the one clearly symmetric layer-0 QK: trace fraction +0.52, cos(u1,v1) +0.66, ‖Qe‖ 5.6, flat spectrum (S1/S2 1.09). Its write space is read by the layer-0 MLP (energy fraction 0.39, random ≈ 0.17), and its OV output is spread over many directions (top-3 energy 0.24).
- L0H5 attends almost uniformly (‖Qe‖ 0.27, top sv 0.26), but its OV is nearly rank-1 (sv 24.8, 12.9, 5.85; top-3 energy 0.94). It is a broad average of one scalar feature, and the layer-0 MLP reads it (0.31).
- L0H1, L0H2 and L0H4 have rank-1-dominated, anti-aligned QK (cos(u1,v1) −0.41, −0.54, −0.17; S1/S2 3.6, 5.7, 3.7). Their write subspaces overlap each other (0.41–0.45, against 0.2–0.27 for the others). Layer-1 keys read these subspaces strongly (0.51–0.67 against a 0.17 baseline), and K-composition into layer 1 is 0.23–0.30 against about 0.04 baseline. The layer-0 heads therefore pass a shared piece of previous-character information forward.
- All six layer-1 heads are sharp (top sv about 9.5 against 5.8 for the next one) and nearly identical in how they read the residual stream. Their trace fractions are negative (−0.2 to −0.3).
- Layer 2 keys still read the same layer-0 subspaces (0.4–0.6 for H0, H2, H4, H5). Layers 1 to 3 show no composition beyond baseline.
- Layer 3 has one same-direction matcher, L3H3 (trace +0.43, cos +0.38). Its keys do not read the previous-character subspaces.
- The shuffled hypothesis predicts the opposite: with shuffled lines no character is predictable from its predecessor, so a previous-character pathway feeding sharp keyed matching should not be learned.

**Heads**

- L0H0: local (weak). Top pair is same-direction (cos +0.49) with a moderate gain; its output is not read strongly by later keys.
- L0H1: previous. Anti-aligned top pair (cos −0.41) and a rank-1 OV that overlaps H2/H4. Layer-1 keys read its output (0.57).
- L0H2: previous. Strongly anti-aligned (cos −0.54, cos2 −0.39), a rank-1 OV (top-3 energy 0.92), and K-composition 0.28 into layer 1.
- L0H3: local. Symmetric positive QK (trace +0.52, cos +0.66) with a flat spectrum, so it picks up nearby or similar positions. Its OV spreads identity information over many dimensions, and the layer-0 MLP reads it most of any head (0.39).
- L0H4: previous (weak). Anti-aligned, but with a small gain (sv 2.45) and K-composition 0.23 into layer 1.
- L0H5: broad. Near-uniform attention (‖Qe‖ 0.27) with a single dominant scalar write (sv 24.8). Strongest K-composition into layer 1 (0.37).
- L1H0–L1H5: copy (induction-like, low to moderate confidence). Sharp keyed matching, keys reading the previous-character subspaces (0.51–0.67), queries reading mainly the broad head. The heads are redundant, and the sign of the match cannot be verified from weights.
- L2H0: copy (weak). Keys read the previous-character subspaces (0.58–0.65).
- L2H1: unclear. Low trace (−0.02) and weak reads.
- L2H2: copy (weak). Keys read the previous-character subspaces (0.52–0.55).
- L2H3: unclear. Weak reads on both sides, trace −0.05.
- L2H4: copy (weak). Keys read the previous-character subspaces (0.46–0.55).
- L2H5: unclear. Trace −0.02, moderate key reads.
- L3H0: unclear. Weak same-direction matching (trace +0.15, cos +0.15).
- L3H1: unclear. Trace +0.05, keys read the layer-0 subspaces moderately.
- L3H2: unclear. Trace +0.03, moderate key reads.
- L3H3: copy (same-character matching, not strictly induction). Trace +0.43, cos +0.38, keys do not read the previous-character subspaces.
- L3H4: broad. Low-gain QK (sv 1.89) and a very large OV write (sv 29), with trace 0.00.
- L3H5: unclear. Trace +0.12, moderate key reads.

**Reasoning**

The network is built around previous-character information: layer-0 heads H1, H2 and H4 write a shared, mostly one-dimensional feature that layer-1 and layer-2 keys read, and layer-1 heads match on it sharply. That only pays off when the previous character predicts the next, so the training text is almost certainly unshuffled.

The corpus is much less clear. Nothing in the weights shows a strong indentation or newline-tracking head, which I would expect for Python, and the heavy previous-character reliance and single-feature class encoding look more like romaji. Still, the same-character local copy (L0H3), the broad averaging head (L0H5), and the keyed copy-like matching at layer 1 fit English Wikipedia's mix of repeated words and letter bigrams best. This is weak evidence and my least confident call; I'm choosing English on overall fit rather than on a clear marker.

corpus: english
order: as is
probabilities: python=0.28 romaji=0.32 english=0.40; as is=0.80 shuffled=0.20
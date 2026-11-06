**Observations**

- Layer 0 splits into two groups. L0H0, H1, H4 and H5 have weak QK forms, with top singular values of the bilinear form Bsv = 0.41, 0.20, 0.71 and 0.61, so their attention is close to uniform over the causal context. Their value/output maps are large: OVsv top = 8.07 (H0), 5.66 (H1), 3.40 (H4), 8.33 (H5). They act as running-average writers.
- L0H2 has the sharpest QK in the network (Bsv = 11.32, 10.2, 9.7, 9.6; symmetric eigenvalues ±8.7, ±7.5, ±7.1, ±6.9), but its output map is the weakest of any head (OVsv top = 0.787, against 3.4 to 8.3 for the other L0 heads). This looks like a sharp attention sink that writes almost nothing.
- Layer 0 has no head that combines sharp attention with a large write, which is what a previous-token head would need. I found no clear previous-token head in any layer.
- Layer 1 keys are built from the broad layer-0 writers. The K-composition of L1 heads with L0H5, H0 and H1 is 0.45 to 0.56, against a random baseline of 0.051. L1 queries and values read mostly L0H2, at about 0.10 to 0.15.
- The induction-style composed map M = Qe_B^T Ke_B Wr_A, scored by its symmetric eigenvalues, gives weak token-matching evidence at best. Typical values are pos≈0.45–0.55 and neg≈0.40–0.50. The largest gaps are L3H4←L0H5 (0.568/0.417), L1H4←L0H0 (0.538/0.412) and L2H4←L0H0 (0.534/0.395). L3H1 and L3H5 lean negative.
- Symmetric QK parts are mostly indefinite and balanced, which is also what random matrices give, so they carry little information. The exception is L0H3, whose symmetric part is positive-dominated (eigenvalues +2.50 and −0.46, |S|/|A| = 1.68).
- In the upper layers, L3H5 has a large write (OVsv 16.9) with the weakest QK in its layer (Bsv 2.07). L3H1 has OVsv 10.6 with Bsv 2.6.

I did not run any forward pass. All of the above comes from products, singular values and eigenvalues of the weights, so the head labels are inferences from weight structure and carry low confidence.

**Heads**

- L0H0: broad. Weak QK (Bsv 0.41), large averaging write (OVsv 8.07), and a strong K-source for L1–L3 (0.45–0.52).
- L0H1: broad. Weak QK (Bsv 0.20), OVsv 5.66, same K-readership.
- L0H2: unclear, probably a sink. Sharpest QK in the network, but the weakest output (OVsv 0.79).
- L0H3: copy (weak). Only layer-0 head with a positive-dominated symmetric QK (+2.50 vs −0.46), i.e. similarity or same-character matching.
- L0H4: broad. QK Bsv 0.71, OVsv 3.40.
- L0H5: unclear, possibly recency-weighted. QK is nearly rank-1 (0.607 vs 0.086), OVsv 8.33; the strongest K-source for L1 (0.56).
- L1H0: unclear. Moderate QK (Bsv 4.8); K from L0H0 and L0H5.
- L1H1: unclear. Bsv 7.1; K from L0H5 and L0H0.
- L1H2: unclear. Bsv 8.0, the sharpest in L1; K from L0H5 and L0H0.
- L1H3: unclear. Bsv 7.4; K from L0H0 and L0H5.
- L1H4: copy (weak). Its composed match with L0H0 is the most positive of any L1 head (0.538 vs 0.412).
- L1H5: unclear. Bsv 7.1.
- L2H0: unclear. Bsv 5.6; K from L0H5 and L0H0.
- L2H1: unclear. Bsv 4.2.
- L2H2: unclear. Bsv 4.9; composed match with L0H0 at 0.514/0.399.
- L2H3: unclear. Bsv 4.5.
- L2H4: copy (weak). Composed match with L0H0 at 0.534/0.395.
- L2H5: unclear. Bsv 5.1.
- L3H0: unclear. Bsv 3.6; K from L0H5.
- L3H1: broad. OVsv 10.6 with weak QK (Bsv 2.6); composed match leans negative (0.445/0.495).
- L3H2: unclear. Bsv 3.8, OVsv 9.1.
- L3H3: unclear. Bsv 4.0, OVsv 9.5.
- L3H4: copy (weak). Composed match with L0H5 at 0.568/0.417, the largest gap in the set.
- L3H5: broad. OVsv 16.9, with the weakest QK in layer 3 (Bsv 2.07); composed match leans negative.

No head was confidently identified as previous-token.

**Reasoning**

Shuffling the characters within each line removes all order information inside a line. The best a model can do is track the multiset of letters already seen in the current line and estimate line length. That predicts four broad layer-0 heads with large value maps, and upper layers whose keys are built from running averages. That is what the weights show: L0H0, H1, H4 and H5 average, and layers 1–3 read those averages through K.

Training on as-is text would normally produce a sharp previous-token head in layer 0 or 1, because bigram structure is the most predictable signal, and an induction circuit on top of it. Neither appears. No head pairs sharp attention with a large write, and the composed-match gaps are small (at most about 0.15). So shuffled training is the better fit, though the evidence is weak.

For the corpus, I cannot separate the three cleanly. English is my first choice. Its long lines fit a bag-of-letters average over one paragraph in a 128-character window. Python is second: the short lines and dense spaces would need newline-anchored heads, and L0H2 could be one, although its tiny output argues against that. Romaji is least likely, because consonant–vowel alternation would have required a previous-token head.

corpus: english
order: shuffled
probabilities: python=0.30 romaji=0.25 english=0.45; as is=0.35 shuffled=0.65
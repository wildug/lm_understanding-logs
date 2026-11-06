**Observations**

- **One very sharp positional head in layer 0.** L0H2 has `|QK|=182.4` (the next largest is 41.8), and its QK eigenvalues form three rotation-like pairs of magnitude about 40–47 (imaginary mass 0.60). That looks like offset-based attention rather than content matching. Its output is read mainly by layer-1 queries (Q-composition about 2× random, against about 1.1–1.6× for its key composition).
- **Three nearly uniform layer-0 heads that feed every later layer.** L0H0 (`|QK|=3.0`), L0H1 (`1.8`) and L0H5 (`2.6`) have tiny QK norms, so they average over context. Their outputs are read by the keys of all layer-1 heads (K-composition about 9–10× random, most strongly from L0H5), and by layer-2 and layer-3 keys (about 2–6× random).
- **Layer 1 is sharp and dissimilarity-seeking.** The layer-1 QK norms are 24–42, but their symmetric parts are mostly negative (`sym_posfrac` 0.32–0.36, `realmass` −0.64 to −0.73). That means attention favours keys unlike the query.
- **Negative value-output maps in layers 1–3.** The OV eigenvalues are mostly negative-real (`realmass` −0.66 to −0.89 in layers 1–2 and most of layer 3), so most heads write back the negative of what they attend to. I found no clear positive-eigenvalue copy heads.
- **Layer 3 has two similarity-seeking heads.** L3H1 (`sym_posfrac` 0.74, `realmass` 0.86) and L3H0 (`0.61`, `0.62`) favour keys similar to the query, but their OV is negative, which points to repeat suppression rather than copying.
- **No clear induction chain.** Layer-1 to layer-2 composition is weak (Q about 1.3×, K not in the top list), so the previous-token-to-key-then-copy pattern is not visible.
- **Layer-0 attention reads a subset of dimensions.** 52 entries of `ln1_w.0` are below 0.05 and 54 are above 0.5.

These are weight-only signals, so the picture is partial and I'm not confident in it.

**Heads**

- L0H0: broad. Tiny QK (`|QK|=3.0`), nearly uniform attention; OV is rotation-like mixing; strong key source for all layer-1 heads.
- L0H1: broad. Tiny QK (`1.8`), same mixing OV; strong key source for layer-1 heads.
- L0H2: previous (low confidence). Very sharp, rotation-like positional QK (`182`, imaginary mass 0.60); feeds layer-1 queries at about 2×. Evidence is its offset-type QK, not a direct check of which offset it attends to.
- L0H3: local (low confidence). Moderate QK (`11.4`) with a few leading eigenvalues; no clean copy or positional signature.
- L0H4: unclear. Moderate QK (`6.6`) dominated by a single eigenvalue (2.5), so it attends on one feature direction; cannot tell which.
- L0H5: broad. Small QK (`2.6`); the strongest key source for every later layer.
- L1H0–L1H5: unclear. Sharp QK (`24–42`), dissimilarity-seeking (`sym_posfrac` 0.32–0.36), negative OV (`realmass` −0.64 to −0.89). Anti-matching pattern; no clear induction or copy evidence.
- L2H0–L2H5: unclear. Sharp QK (`25–39`); L2H0, L2H1 and L2H3–L2H5 are rotation-dominated; OV mixed to negative.
- L3H0: unclear. Similarity-seeking QK (`sym_posfrac` 0.61) with negative OV, consistent with repeat suppression.
- L3H1: unclear. Strongest similarity-seeking QK (`sym_posfrac` 0.74) with negative OV; same-character attention without the induction structure. Not labelled copy because induction is not evidenced.
- L3H2–L3H4: unclear. Rotation-dominated QK and mixed OV.
- L3H5: unclear. Small QK (`11.9`), OV with large amplification (top |eig| 8.5).

**Reasoning**

The one very sharp, offset-type head in layer 0 suggests the model relies on exact local position, which fits text with strong sequential structure. A shuffled-trained model would have little use for this, because within-line order is destroyed. The absence of positive copy OV heads and of a clean induction chain argues against Python, where repeated identifiers would normally produce such heads. Romaji is the best fit for strong offset dependence, because consonant–vowel alternation makes the previous character highly informative. English is a close second because of its local letter structure. Dissimilarity-seeking attention in layer 1 is consistent with consonant–vowel alternation, though the sign conventions make this hard to confirm.

corpus: romaji
order: as is
probabilities: python=0.25 romaji=0.45 english=0.30; as is=0.72 shuffled=0.28
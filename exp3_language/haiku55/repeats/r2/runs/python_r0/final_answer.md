Observations:

- **Layer-0 uniform head.** L0H4 has near-zero QK (`|M|_2` = 0.036, `|Qe|` = 0.64, `|Ke|` = 0.84), so its attention is almost uniform over the causal prefix. Its OV is the largest in layer 0 (`|OV|_F` = 17.2) and its top singular direction carries 65% of the energy. L0H0 and L0H3 write into the same top-3 output subspace (overlap 0.99 and 0.98). Call this the "summary" subspace.
- **Layer-0 asymmetric heads.** L0H1 and L0H5 are the only sharp layer-0 heads (`|M|_2` = 4.8 and 3.3). Their QK forms are the most asymmetric (antisymmetric energy 0.55 and 0.61, against about 0.5 for a random form). They write their own subspaces (overlap with the summary subspace 0.04 and 0.08), and their QK forms are partly aligned (cosine 0.41). Asymmetric, sharp, positional-like attention is what a local or previous-character head looks like.
- **Symmetric heads.** L0H2 (antisymmetric 0.30) and L0H0/L0H3 (about 0.40) are more symmetric, which suggests same-character matching rather than positional attention.
- **Composition.** The strongest key inputs to later heads come from L0H4 (0.47–0.50 into L1 keys) and L0H0 (0.37–0.40). L0H1 and L0H5 reach later heads only at about 0.1–0.15, against a random baseline near 0.05. I found no prev-token-to-key path of the kind an induction circuit needs.
- **Deep layers.** Layer 1–2 heads have large, sharp QK (`|M|_2` 3–9) but antisymmetric energy near 0.5, so they show no positional structure. Layer-3 heads write strongly into the summary subspace (overlap 0.69–0.93), and L3H5 is the one symmetric head there (antisymmetric 0.39).
- **MLP.** `W_proj.3` has top singular value 28.2 with rank90 = 25, against about 7–10 for other MLP output matrices. Layer 3 writes a few dominant directions, plausibly the summary feature used for output.

Heads:
- L0H0: broad. Low QK (`|M|_2` 0.71), symmetric-leaning (antisymmetric 0.41), same output subspace as L0H4 (0.99), and the second strongest key input to layer 1 (0.37–0.40).
- L0H1: previous. Sharp (`|M|_2` 4.8) and asymmetric (0.55), with its own output subspace (0.04 overlap). Evidence is the asymmetry and sharpness; the composition with later heads is weak.
- L0H2: unclear. Most symmetric head (0.30) with soft QK (`|M|_2` 1.06), so it looks like same-character matching, but it is weak. Partial output overlap with the summary subspace (0.63).
- L0H3: broad. Moderate QK (1.3), symmetric-leaning (0.40), output in the summary subspace (0.98).
- L0H4: broad. Uniform averaging (`|M|_2` 0.036), largest OV, top energy 0.65, and the strongest key input to every layer-1 head (0.47–0.50).
- L0H5: local. Sharp (3.3) and the most asymmetric head (0.61), with a unique output subspace (0.08) and QK partly aligned with L0H1 (0.41).
- L1H0: broad. Moderate QK (`|M|_2` 2.8, `|M|_F` 5.2), keys fed mainly by L0H4/L0H0, and a weak link to the summary subspace (0.40).
- L1H1: unclear. Sharpest QK in layer 1 (`|M|_2` 9.2), no positional structure (antisymmetric 0.50), spread output (top energy 0.08).
- L1H2: unclear. QK `|M|_2` 6.5, antisymmetric 0.51, output partly in the summary subspace (0.29).
- L1H3: unclear. QK `|M|_2` 7.3, antisymmetric 0.52, weak summary overlap (0.18).
- L1H4: unclear. QK `|M|_2` 6.8, antisymmetric 0.52, summary overlap 0.26.
- L1H5: unclear. QK `|M|_2` 8.1, antisymmetric 0.49, summary overlap 0.13.
- L2H0: unclear. High-rank QK (`|M|_F`/`|M|_2` ≈ 4), large `|Q|` and `|K|` (about 11), antisymmetric 0.50, partial summary overlap (0.31).
- L2H1: unclear. Same pattern as L2H0 (antisymmetric 0.48, summary overlap 0.28).
- L2H2: unclear. Largest `|M|_F` in the model (22.4), antisymmetric 0.48, summary overlap 0.32.
- L2H3: unclear. Same pattern (antisymmetric 0.51, summary overlap 0.31).
- L2H4: unclear. Antisymmetric 0.50, summary overlap 0.21.
- L2H5: unclear. Antisymmetric 0.50, summary overlap 0.58, `|M|_2` 3.4.
- L3H0: unclear. Antisymmetric 0.49, output mostly in the summary subspace (0.69).
- L3H1: unclear. Antisymmetric 0.49, summary overlap 0.78.
- L3H2: unclear. Antisymmetric 0.50, summary overlap 0.80, large OV (`|OV|_F` 27).
- L3H3: unclear. Antisymmetric 0.50, summary overlap 0.75, largest OV (`|OV|_F` 38).
- L3H4: unclear. Antisymmetric 0.50, summary overlap 0.70.
- L3H5: unclear, with a possible same-character matching role. Antisymmetric 0.39 (the most symmetric layer-3 head) and summary overlap 0.93, but no induction-style evidence.

Reasoning: The two sharp, asymmetric layer-0 heads (L0H1, L0H5) indicate that the network uses strong previous-character dependence, which fits text with bigram or syllable structure. Shuffled-within-line text carries almost no such dependence, so it would not be expected to produce these heads, which is why I favour as-is over shuffled. The network shows no induction circuit: no prev-token head feeds the keys or queries of later heads. Python source is highly repetitive (keywords, identifiers), and a code model would normally learn induction heads, so Python is less likely. The strong, global summary feature (L0H4, read by all later keys and written back by layer 3) fits running letter or space statistics of ordinary prose. Between English and romaji, I lean English: English word-level statistics would plausibly need the summary feature, whereas romaji's strict consonant–vowel alternation would more likely lean on local heads with less global use. This is weak evidence, and romaji remains quite possible.

corpus: english
order: as is
probabilities: python=0.25 romaji=0.30 english=0.45; as is=0.70 shuffled=0.30
**Observations**

- No clear copy (induction) circuit. Heads that could supply a previous-token signal (L0H2 and L0H3) have K-composition into layers 1 to 3 of only 0.05 to 0.14, and layer-1 to layer-2 K-composition is at baseline (about 0.05). A copy-heavy corpus such as Python would usually leave a strong induction signature, so this argues against Python as-is.
- Four of six layer-0 heads are broad, with near-uniform attention and large outputs. The QK norms are small (L0H0 |QK| = 0.44, L0H1 = 0.24, L0H4 = 0.85, L0H5 = 0.62), while the OV norms are large (L0H0 = 9.0, L0H1 = 7.0, L0H4 = 4.0, L0H5 = 9.3). Their outputs feed the layer-1 keys strongly (K-composition about 0.47 to 0.56, against a baseline of 0.05) but barely feed the MLPs (0.02 to 0.04).
- The one very sharp head is L0H2 (|QK| = 32.6, top singular value 11.3, symmetric eigenvalues ±7 to 9, against norms of 1.0 to 3.2 for the other layer-0 heads). Its output is small (|OV| = 2.5), but it feeds the MLPs at the highest rate among layer-0 heads (MLP0 0.076, MLP1 0.082, against 0.02 to 0.04 for the broad heads). A sharp, position-dependent head that feeds the bigram-computing MLPs suggests the data had strong dependence on the immediately preceding characters.
- Layer 0 has very low LayerNorm gains on many dimensions (ln1_w.0 mean 0.240, min -0.001), so layer 0 uses a sparse subset of the residual stream.
- Layers 1 to 3 have large QK norms (7 to 20) but no self-matching structure: their top singular pairs are not aligned (|cos| below 0.2), and their symmetric parts have balanced ± eigenvalues, which looks positional rather than token-matching.
- Layer 3 writes very large outputs (|OV| up to 45.4 for L3H5, 40.9 for L3H1).

**Heads**

- L0H0: broad. Near-uniform attention (|QK| 0.44, rank-1 share 0.89), |OV| 9.0, K-composition into L1 0.48 to 0.53, but it barely feeds the MLPs (0.03).
- L0H1: broad. |QK| 0.24, |OV| 7.0, K-composition into L1 0.47 to 0.51.
- L0H2: previous (low confidence). Sharpest QK in the model with a balanced symmetric spectrum, small OV (2.5), and the highest MLP0/MLP1 feed among layer-0 heads (0.076 and 0.082), with strong Q/V-composition into L1H2 to L1H5 (0.10 to 0.15). Probably attends to the last character or two.
- L0H3: unclear. Self-matching: top singular vectors aligned (cos 0.74) and 83% of QK energy in the top singular value, so it probably attends to similar characters (same-character or same-class attention), not induction. |OV| 1.8, feeds MLP0 at 0.073.
- L0H4: broad. |QK| 0.85, |OV| 4.0, K-composition into L1 0.46 to 0.50.
- L0H5: broad. Near-rank-1 QK (share 0.96), |OV| 9.3, K-composition into L1 0.51 to 0.56.
- L1H0: unclear. |QK| 7.1, balanced symmetric eigenvalues (±2 to 2.5), reads layer-0 broad heads via keys; no copy composition.
- L1H1: unclear. |QK| 10.5, symmetric eigenvalues ±3 to 3.7, no self-matching (cos -0.04).
- L1H2: unclear. |QK| 12.4, symmetric eigenvalues ±3.7 to 4.3, feeds MLP1 at 0.072.
- L1H3: unclear. |QK| 11.0, feeds MLP1 at 0.087 (among the highest in layer 1).
- L1H4: unclear. |QK| 11.6, feeds MLP1 at 0.084.
- L1H5: unclear. |QK| 10.7, feeds MLP1 at 0.083.
- L2H0: unclear. |QK| 19.5, QK spread over many dimensions (top share 0.08), no composition above baseline.
- L2H1: unclear. |QK| 16.5, same pattern.
- L2H2: unclear. |QK| 12.9, top share 0.14, no copy composition.
- L2H3: unclear. |QK| 16.7, same pattern.
- L2H4: unclear. |QK| 18.8, same pattern.
- L2H5: unclear. |QK| 18.0, same pattern.
- L3H0: unclear. |QK| 17.9, |OV| 22.6, no composition signal (the output side is not available).
- L3H1: unclear. |QK| 14.7, |OV| 40.9, most QK-symmetric layer-3 head (0.78).
- L3H2: unclear. |QK| 12.1, |OV| 26.9.
- L3H3: unclear. |QK| 12.8, |OV| 27.4.
- L3H4: unclear. |QK| 14.9, |OV| 24.2.
- L3H5: unclear. |QK| 6.7, |OV| 45.4 (largest output norm).

**Reasoning**

The sharp layer-0 positional head (L0H2), which feeds the MLPs, and the lack of any induction circuit suggest the network used local, sequential dependence and not long-range copying. That fits the as-is setting better than shuffled lines, where the order inside each line is random and a sharp previous-token head would be wasted. The four broad layer-0 heads that act as context-bag keys are weaker evidence for shuffled, so my confidence in as-is is only moderate.

Among the as-is corpora, Python would be expected to show strong copy circuits (repeated identifiers and keywords), and none appear. English would show some copying and word-level structure. Romanized Japanese literature has strong consonant-vowel phonotactics, which depend on the immediately preceding character, and comparatively little long-range repetition. That fits L0H2's local role best, so I pick romaji, though English is close.

**corpus:** romaji
**order:** as is
**probabilities:** python=0.27 romaji=0.38 english=0.35; as is=0.62 shuffled=0.38
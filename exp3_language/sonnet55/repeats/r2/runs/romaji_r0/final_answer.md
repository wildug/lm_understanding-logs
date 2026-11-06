**Observations:** Layers 1–3 look mostly like noise, not like a model that routes information through attention.

- **Layer 0 is the only layer with clear structure.**
  - L0 heads 1, 2, 4 and 5 have rank-1 QK with tiny singular values: top QK sv 0.15, 0.10, 0.08 and 0.032, against about 0.01 for entry-shuffled controls.
  - A rank-1 QK cannot make a sharp "previous token" head, because every query then prefers the same key.
  - Their OV is rank 2 and huge: L0H5 has sv 16.3 and 8.8, L0H1 3.4 and 2.0, L0H2 2.6 and 1.4.
  - They share one input direction (OV-input cosine 0.94) and write the same 2-D subspace.
  - Every later head reads that subspace on the key side: L1–L3 K-composition from L0H1/2/4/5 is 5–10 times the random level, and the top key directions of L1 and L2 heads have 0.8 or more of their energy in it.
  - L0H3's QK is 94% token×token. It has no positional QK part and its q-side and k-side subspaces coincide (principal cosines about 0.99 for roughly 26 dimensions). That subspace is probably the character-embedding subspace.
  - L0H0's QK is also token-keyed (58% token×token) and low-rank (sv 0.248, 0.102).
  - The OV of L0H0 and L0H3 reads mostly outside that subspace, apparently the positions of the attended characters.
- **Layers 2 and 3 are close to random.**
  - QK Frobenius norms are within about 5–10% of entry-shuffled baselines (L3H0 2.03 vs 1.97, L3H5 1.67 vs 1.61).
  - Top QK sv are 0.3–0.45, flat, against 0.3–0.4 for random.
  - The cross-head overlaps are random-like (about 0.2).
- **The MLP weights look noise-dominated.**
  - W_fc.1–3 row norms are almost all 1.9–2.3 and W_proj.1–3 column norms are similar. That is what N(0, 0.1²) noise gives (0.1·√384 ≈ 1.96).
  - Only MLP 0 is heterogeneous: W_fc.0 row norms run from 0.37 to 2.7.
- **Layer 1 is one shared mechanism.**
  - All six heads have top QK sv of about 1.1–1.19 (random about 0.2) and nearly the same rank-2 QK.
  - The query side reads the MLP0 outputs. The key side is the L0 averaging group's 2-D output.
  - The L1 OV matrices are mutually unrelated (cosine about 0).
- **The output end looks like a bag-of-features readout.**
  - L3H4 has OV sv 21.3, 17.7 and 17.0 (random about 6) with a near-random, diffuse QK.
  - L3H1, L3H2 and L3H3 have OV sv of 8–11 against about 4–6 for random.
- **There is no sign of previous-token or induction machinery.**
  - No L0 head has a large position×position QK block.
  - K-composition from the L0, L1 and L2 attention heads into later heads is about 1.0, apart from the rank-2 averaging group.
  - L0H3's output is the only one that L1 queries and values read strongly (Q-comp about 2).

**Heads:**
- L0H0: broad. Its QK is a low-rank token-keyed rule with no distance term; it reads the positions of the characters it attends to.
- L0H1: broad. Rank-1 QK with sv 0.15, rank-2 OV with sv 3.4 and 2.0, feeding the shared averaging group.
- L0H2: broad. Rank-1 QK, rank-2 OV, same group.
- L0H3: broad. Pure token×token attention table, no positional QK. It reads the positions of the attended characters and is a content-keyed lookup rather than a distance-based head.
- L0H4: broad. Rank-1 QK and rank-2 OV in the same group.
- L0H5: broad. Near-uniform attention (QK sv 0.032) and a very large OV (sv 16 and 9): a high-gain average of the token features.
- L1H0: broad. Shared rank-2 QK, key side is the averaging group's output, so it behaves like a sink or early-position head.
- L1H1: broad. Same shared QK and evidence as L1H0.
- L1H2: broad. Same shared QK and evidence as L1H0.
- L1H3: broad. Same shared QK and evidence as L1H0.
- L1H4: broad. Same shared QK and evidence as L1H0.
- L1H5: broad. Same shared QK and evidence as L1H0.
- L2H0: broad. QK sv 0.69 vs 0.29 random, but keyed on the averaging group's output; no local structure.
- L2H1: broad. QK is near random (norm 2.15 vs 1.96).
- L2H2: broad. QK is near random.
- L2H3: broad. QK is near random.
- L2H4: broad. Mild structure only (sv 0.82), keyed on the averaging group's output.
- L2H5: broad. QK is near random.
- L3H0: broad. QK norm 2.03 vs 1.97 random.
- L3H1: broad. QK near random, OV a little structured.
- L3H2: broad. QK near random, OV a little structured.
- L3H3: unclear. The QK has a mild positive-definite "match" component (trace/nuclear norm 0.41), but its norm is at the random level (1.82 vs 1.79) and I see no induction circuit, so I do not call it copy.
- L3H4: broad. Diffuse QK and a huge flat OV (sv 21, 18, 17), so it looks like a bag aggregator feeding the output.
- L3H5: broad. QK near random.

**Reasoning:** A 4-layer model trained on 1 billion characters of real, ordered text should show previous-character heads and induction/copy heads. Python, English and romaji all have strong local and repeat structure. This network shows none of that.

- Its deep attention is essentially unlearned noise at std about 0.1.
- It has no sharp positional QK anywhere in layer 0.
- Its learned machinery is bag-of-characters averaging (the high-gain 2-D aggregator, the L3 aggregator) plus a few token-keyed lookups of positions.

That is what you would expect when the characters within each line are shuffled. Only the line's letter counts and the position in the line are then informative.

This reading has limits. I could not recover the embeddings, so I cannot label individual characters, and I cannot compare unigram statistics, which would separate the corpora directly.

For the corpus, my pick is a weak lean towards Python.

- Python lines are short, so knowing the column (the position of the last newline) matters a lot. That fits the fine positional reading in L0H0 and L0H3 and the strong line-level aggregation.
- Python lines also differ a lot in letter composition, which makes the high-gain bag aggregators more useful there than for Wikipedia or Aozora paragraphs, which are long and statistically uniform.

Python without shuffling is unlikely, since it would need strong copy heads for repeated identifiers.

corpus: python
order: shuffled
probabilities: python=0.40 romaji=0.27 english=0.33; as is=0.29 shuffled=0.71
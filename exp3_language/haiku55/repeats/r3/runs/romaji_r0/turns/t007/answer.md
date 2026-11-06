Observations: The weights show a positional computation in layer 0, a previous-character pathway, and layer-1 attention that is driven by position. There is no clear induction circuit.

- **Positional subspace in layer 0.** Two input directions read by the layer-0 averagers (H01, H05) are read heavily by layer-0 queries and keys, at 0.17–0.47 of query or key energy against a random baseline of 0.005 (e.g. L0H5 query 0.472, L0H0 key 0.262). MLP0 ignores them (read energy 0.0038). Layer-0 H01, H02, H04 write the same output direction, up to sign (cos −0.98, −0.92, +0.83), with rank-1 OV (effective rank about 1.7). H05 writes a separate rank-1 direction (singular values 16.3, 8.8, 2.8). So layer 0 computes cumulative means of a positional signal, not of token identity.
- **Previous-character pathway.** L0H3 has a sharp, direction-balanced form in the positional block (asym/sym 1.02; sym 1.20, asym 1.22; logit budget 11.6). Its output is read by MLP0 (composition 2.14, the strongest MLP0 reader) and by layer-1 values (2.2). Previous-character information reaches the MLP through this path.
- **Local similarity.** L0H0 is symmetric-dominant in the positional block (sym 1.25, asym 0.81), a position-similarity kernel.
- **Layer 1 attention is position-gated.** All six layer-1 heads have logit budgets of 107–120. Their keys draw 0.37–0.43 of their energy from the averager output channel (random 0.005). Their queries read the copy channel only weakly (0.07–0.11 against 0.042). Layer-1 keys do not read the layer-0 token-copy writes, so there is no evident induction circuit.
- **Layers 2–3.** Layer-2 keys still read the averager channel (H0 0.21, H4 0.14). Layer-3 heads have small positional asymmetry (asym/sym 0.07–0.16 for H1–H5) and modest budgets (46–88).

Heads:
- L0H0: local. Symmetric-dominant positional form (sym 1.25 vs asym 0.81; query and key read positions 0.24 and 0.26). Near-isometric OV (singular values 0.96, 0.90, 0.82) copies recent token features. Medium-low confidence.
- L0H1: broad. Rank-1 OV averages the positional direction v01 (effective rank 1.7). Budget 7.1. Its output is read by layer-1 keys (composition 7.4).
- L0H2: broad. Averager of the same direction as H01 (sign-flipped). Budget 4.9, query positional energy 0.31. Writes to layer-1 keys (7.7).
- L0H3: previous. Balanced positional block (asym/sym 1.02), sharp (budget 11.6), copy-type OV (effective rank 19.7, flat spectrum). Read by MLP0 (2.14) and layer-1 values (2.2).
- L0H4: broad. Averager of v01 (effective rank 1.7, budget 3.8). Writes to layer-1 keys.
- L0H5: broad. Nearly uniform (budget 1.5), rank-1 OV (singular values 16.3, 8.8, 2.8). Strongest writer into layer-1 keys (10.0). Queries read the positional direction (0.47), keys barely (0.01).
- L1H0: unclear. Budget 120. Keys draw 0.37 of their energy from the averager channel. Positional query and key energies are at baseline (0.005 and 0.022). Most likely broad over early window positions.
- L1H1: unclear. Same pattern as L1H0 (budget 117, averager key 0.40).
- L1H2: unclear. Same pattern (budget 119, averager key 0.43).
- L1H3: unclear. Same pattern (budget 120, averager key 0.43).
- L1H4: unclear. Same pattern (budget 107, averager key 0.40, highest copy-query energy 0.108).
- L1H5: unclear. Same pattern (budget 116, averager key 0.38).
- L2H0: unclear. Keys read the averager channel (0.21). Budget 125.
- L2H1: unclear. Budget 104. Little averager key reading (0.08).
- L2H2: unclear. Budget 93, averager key 0.11.
- L2H3: unclear. Budget 90. Positional block tiny (sym 0.03, asym 0.04), so no clear pattern.
- L2H4: unclear. Highest budget in the network (147). Averager key 0.14.
- L2H5: unclear. Budget 111. Positional block tiny.
- L3H0: unclear. Budget 84, asym/sym 0.43.
- L3H1: unclear. Budget 67, asym/sym 0.15.
- L3H2: unclear. Budget 75, asym/sym 0.08.
- L3H3: unclear. Symmetric-dominant (sym 0.24 vs asym 0.02, the highest symmetry in layer 3), so similarity-based rather than directional. No copy evidence, so not labelled copy.
- L3H4: broad. Lowest budget (46). Effective-rank 10 OV writer, no positional asymmetry.
- L3H5: unclear. Budget 88, asym/sym 0.16.

Reasoning: The model uses order. A previous-character head feeds MLP0, a local head is present, and the attention is position-gated. Those are the signatures of ordered text. A model trained on shuffled lines would have no use for a directional previous-character head. It would also need token-identity averages over the current line to count letters, and instead its averagers read positional directions the MLP ignores. So as-is is favoured.

For the corpus, the previous-character bigram path is the clearest sequential mechanism. Romaji's consonant-vowel alternation makes the previous character nearly decisive without any token-keyed long-range attention. The network has no keys that read token identity (newline or space), which python's indentation structure would need, and no induction, which english's word repetition would reward. So romaji is my best guess, with weak support.

corpus: romaji
order: as is
probabilities: python=0.26 romaji=0.42 english=0.32; as is=0.80 shuffled=0.20
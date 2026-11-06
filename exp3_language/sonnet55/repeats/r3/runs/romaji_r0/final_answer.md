Observations: I could only see the transformer blocks, not the embeddings or output layer, so the labels below come from weights alone and are inferences, not measured attention patterns.

- **Layer-0 weights.** Four heads (L0H1, H2, H4, H5) are near-duplicates.
  - Their QK is almost rank 1 and tiny (top QK singular value/8 = 0.150, 0.102, 0.080, 0.032).
  - Their OV is rank ~2 (OV cosines 0.59–0.93 between them).
  - L0H5 has a very large OV (singular values 16.3 and 8.8).
  - All four write into the same dims (21, 39, 58, 99) and read mostly the positional subspace.
  - This looks like near-uniform averaging of position features. I take dim 21 to be a position-0 "sink" signal, not a token signal.
- **Sink in later layers.** In L1–L3 the top QK key direction of almost every head is dim 21 (v[21] ≈ 0.7–0.9; L3H3 and L3H4 do not use it). The query side uses dims 99, 39 and 58. The L0 broad heads feed this at 30–80× chance.
- **L0H3 as a positional head.**
  - Its QK is rich (effective rank 22, flat spectrum 0.244, 0.223, 0.201, …).
  - Its QK reads only the positional subspace.
  - Its V reads a different, token-like subspace.
  - Its QK trace is positive (+1.34) with complex eigenvalue pairs, as expected for a relative-offset pattern.
- **Previous-token plus induction circuit.**
  - Take the subspace read by the value matrices of L0H3 and L0H0 (28 dims) as a stand-in for the token space.
  - Define the induction score as the normalized trace of Pᵀ·(Wqᵀ Wk)·OV_a·P, where P is that token subspace and OV_a is the output-value map of an earlier head.
  - For L3H3 with L0H3 as the earlier head, this score is +0.50 (Q on current token, K on the previous-token info L0H3 writes). Q on the previous token with K on the previous token gives +0.44, and Q on the previous token with K on the raw token gives −0.26.
  - No other head/earlier-head pair exceeds 0.12.
  - L3H3's OV reads raw token directions (2.1× chance) and writes into the logit-like subspace (5.2× chance).
  - L3H3's QK is almost entirely positive eigenvalues (trace 5.82, positive/negative eigenvalue mass 6.04/0.22). That is content matching, not position.
- **Where positions are used.** Layers 1–3 do not read absolute position in their queries (0.9× chance). Positional attention exists only in layer 0, and later heads work from content plus the sink.
- **Training size.** All layers grew from the initial std 0.02 to ~0.1, so all four layers were trained heavily.

Heads:
- L0H0: broad. QK is rank 1 on positional dims (0.248, then 0.102), so it is a monotone positional bias and cannot make a local peak. V reads tokens.
- L0H1: broad. Near-uniform averaging head from the duplicated group; QK tiny (0.15), reads positional features.
- L0H2: broad. Same group, QK 0.10, OV cosine 0.93 with H1.
- L0H3: previous. Positional QK with a flat 22-dim spectrum (a sharp offset peak), V reads tokens. L3H3's K reads its output as previous-token information, and L1 queries and values read it at 4× chance.
- L0H4: broad. Same group, QK 0.08.
- L0H5: broad. Same group, QK ≈ 0.03 (essentially uniform), with the huge OV writing the sink dims.
- L1H0: broad. Key is dim 21 (0.90) with sink-dominated top QK (1.19); Q and K also read L0H3's output.
- L1H1: broad. Same pattern as H0 (key dim 21, 0.88).
- L1H2: broad. Same pattern as H0 (key dim 21, 0.91).
- L1H3: broad. Same pattern as H0 (key dim 21, 0.89).
- L1H4: broad. Same pattern as H0 (key dim 21, 0.90).
- L1H5: broad. Same pattern as H0 (key dim 21, 0.90). The six L1 heads have QK cosine ≈ 0.36 with each other and no positional query.
- L2H0: broad. Key dim 21 (0.90), sink-share 0.85.
- L2H1: unclear. Sink share only 0.53 and a high-rank content QK.
- L2H2: broad. Key dim 21 (0.89), sink-share 0.81.
- L2H3: unclear. Sink share 0.67 and a flat high-rank QK.
- L2H4: unclear. Sink share 0.68 and a flat high-rank QK.
- L2H5: unclear. Sink share 0.70 and a flat high-rank QK.
- L3H0: unclear. Weaker sink (0.50), positive-trace content QK.
- L3H1: unclear. Weaker sink (0.49), content QK.
- L3H2: broad. Key dim 21 (0.81).
- L3H3: copy. Induction head: K reads L0H3's previous-token output, Q reads the current token, V is the raw token written into logit space.
- L3H4: broad. Weak QK (0.62 Frobenius) and no sink, so near-uniform attention. OV is huge (Frobenius 49, 8 dominant singular values) and writes into the logit subspace, like a bag-of-context prior.
- L3H5: broad. Key dim 21 (0.80).

Reasoning:
- **Order.** A sharp, rich positional previous-token head in layer 0, and a late head whose K-composition with it forms an induction circuit, only make sense if the order of characters inside lines carries information. With randomly shuffled lines there is no previous-character or "what followed the earlier occurrence" signal to exploit. The deeper layers' large, structured, high-rank QK matrices also argue against shuffled text. Shuffled text would more likely give only bag-of-characters, uniform-attention heads.
- **Corpus.** I found no decisive weight-only discriminator.
  - There is one previous-token head and a single induction head, which is rather modest and sits in the last layer. That is slightly less than I would expect for Python, where copying identifiers is very valuable.
  - There is no token-specific newline or indentation attention. Keys read the token subspace at or below chance, and the sink is positional.
  - The model leans on broad context statistics, which is consistent with English Wikipedia text.
  - The final-layer write spectrum has ~28 smoothly decaying dimensions and no cliff at ~23. That mildly argues against romaji, which would have no use for the letters l, q, v, x.
  - This evidence is weak, so the corpus estimates stay close to the prior.

corpus: english
order: as is
probabilities: python=0.33 romaji=0.29 english=0.38; as is=0.93 shuffled=0.07
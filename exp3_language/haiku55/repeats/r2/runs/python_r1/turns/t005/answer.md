**Observations:** I did not run the network. Everything below comes from weight-only linear algebra, so the head labels are inferences, mostly low-to-medium confidence.

- **Token-identity subspace.** The OV maps of L0H0 and L0H4 are almost entirely inside one 32-dim subspace P: `|Wo' P|/|Wo'|` is 0.95 and 0.99, and `|OV|F` is 8.7 and 25.8. Both are identity-like there (`trace(P'OV P)/|P'OV P|F` = +0.50 and +0.63). I take P to be the character-identity directions.
- **Broad averaging.** `|Wq^T Wk|F` for L0H4 is 0.77, against 6–46 for the other layer-0 heads. Its attention is therefore close to uniform, so it averages character identity over the context.
- **Downstream reading.** L0H0 and L0H4 K-compose into every layer-1 head with score 0.28–0.33 (random baseline about 0.05). Layer-1 keys read P strongly (`|Wk P|/|Wk|` = 0.54–0.59, random about 0.29), while queries read it weakly.
- **Directional token-pair QK.** In P the layer-1 blocks are large (`|B|F` 10–12) and indefinite. Their symmetric-energy fraction is 0.65–0.68 against 0.72 for random. Layer-2 heads H2–H4 are more directional still (0.55–0.58). Directed content retrieval of this kind is what order-dependent statistics would produce.
- **Sharp asymmetric head.** L0H5 has the largest QK norm in layer 0 (46) and the most antisymmetric one (symmetric fraction 0.62, random 0.71).
- **Same-character attention.** L3H5 has a symmetric token block (0.89) with strong positive self-match (trace +3.6) and an OV of −1.5 in P. It attends to earlier occurrences of the same character and writes their negative.
- **Negative token writes.** Almost every layer-1 to layer-3 head writes negative token identity in P (`trace(P'OV P)/|P'OV P|F` between −0.65 and −1.99). The sign depends on the unembedding, which I cannot see, so this does not by itself prove suppression.
- **No clear induction.** No layer-1 to layer-3 head has a positive token-identity copy with a prev-token key path, and the only sharp layer-0 writer (L0H5) writes mostly outside P.

**Heads:**
L0H0: broad, low confidence. Writes almost only into P (0.95, positive identity) with moderate QK (6.5), so it likely averages character identity over context.
L0H1: unclear. Sharp QK (32.5) but nearly symmetric (0.76), and writes mostly outside P (0.36). Probably positional or line-structure.
L0H2: broad, low confidence. Weak QK (9.1) and a small OV (8.6) with near-zero trace.
L0H3: local, low confidence. Moderate QK (11.5), symmetric (0.74), writes 58% into P with positive identity (+0.23).
L0H4: broad. QK norm 0.77 (near-uniform attention) with a large positive identity write (|OV| 25.8, +0.63), so it averages character identities over the context.
L0H5: previous (low-medium confidence; could be local). The sharpest and most directional layer-0 QK (46, symmetric fraction 0.62), with positive self-match in P (+1.48) and a negative identity write (−0.73).
L1H0: unclear. Keys read P (0.44); token block antisymmetric-leaning (0.74); OV in P −1.03. Content-based retrieval.
L1H1: unclear. Token block |B| 12.0, indefinite symmetric part (+5.5/−3.9), antisymmetric 6.0, keys read P at 0.57. Directed character-pair retrieval.
L1H2: unclear. Same pattern: |B| 10.2, symmetric +5.1/−3.4, keys read P at 0.56.
L1H3: unclear. Same pattern: |B| 12.2, symmetric +6.0/−4.1, keys read P at 0.59. Strongest layer-1 match.
L1H4: unclear. Same pattern: |B| 10.9, symmetric +5.4/−3.6, keys read P at 0.58.
L1H5: unclear. Same pattern: |B| 10.7, symmetric +4.9/−3.5, keys read P at 0.54.
L2H0: unclear. Directional token block (symmetric fraction 0.63), OV in P −1.68.
L2H1: unclear. Weak directional token block (|B| 3.3, symmetric fraction 0.77) with positive self-match (+1.8).
L2H2: unclear. Most directional token block (symmetric fraction 0.56, antisymmetric 4.1), keys read P at 0.44.
L2H3: unclear. Directional token block (symmetric fraction 0.55, |B| 6.0).
L2H4: unclear. Directional token block (symmetric fraction 0.58, |B| 6.7).
L2H5: unclear. Mildly directional token block (symmetric fraction 0.66, |B| 3.3).
L3H0: unclear. Mildly symmetric token block (0.73) with positive self-match (+1.1).
L3H1: unclear. Symmetric token block (0.77) with strong positive self-match (+1.9), OV −1.35.
L3H2: unclear. Token block symmetric fraction 0.65, |B| 2.9.
L3H3: unclear. Weak token block (|B| 1.5), no self-match, OV −0.65.
L3H4: unclear. Token block symmetric fraction 0.68, |B| 2.6.
L3H5: unclear (same-character attention, not induction). Symmetric token block (0.89) with very strong positive self-match (+3.6), writing the negative of the attended character (OV −1.5).

**Reasoning:** Order looks used rather than ignored. The directional token-pair retrieval in layers 1–2 (symmetric fraction 0.55–0.68 against 0.72 random) and the sharp asymmetric layer-0 head L0H5 both need position or sequence information. A shuffled-text model would more likely show symmetric same-character matching or bag-style averaging, so `as is` is favoured.

For the corpus, the evidence is weak. There is no clear previous-character head writing character identity, and no positive induction copy, which argues against python and against strong copying in general. The layer-3 same-character suppression, the directed word-level retrieval in layers 1–2, and the broad identity averaging are most consistent with English word structure, so `english` gets the highest probability. Romaji would more likely produce a dominant previous-character head, which L0H5 only partly suggests. Python would more likely show positive identifier copying, which is absent. The sign of the token writes is also ambiguous without the unembedding, so this judgement could easily be wrong.

corpus: english
order: as is
probabilities: python=0.25 romaji=0.30 english=0.45; as is=0.65 shuffled=0.35
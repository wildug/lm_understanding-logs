**Observations**

- **Broad averaging head.** L0H5 has almost no query-key signal (`‖W_q^T W_k‖_F` = 1.68, top singular value 1.44), so its attention is nearly uniform over the causal prefix. Its output is nearly rank-1 (top singular value 24.8 of Frobenius norm 29.4, participation ratio 1.8), so it writes a running mean of one scalar feature. Layer-1 keys read this feature more than anything else in the network (composition 0.41–0.50), and layers 2–3 read it more weakly (0.18–0.38).
- **Sharp, low-rank layer-0 heads.** L0H1, L0H2 and L0H4 have nearly rank-1 QK (participation ratio 1.6–2.3). Their query directions align strongly with each other (|cos| 0.8–0.85), and their rank-1 outputs feed layer-1 keys (0.30–0.39). The sign of such a selector is clear, but without the positional embedding I cannot tell whether it selects previous characters or a class of characters.
- **Content-based layer-0 head.** L0H3 is the only layer-0 head with high-rank, large QK (Frobenius 34, participation ratio 23). Its symmetric fraction is 0.43, so it is not same-character matching.
- **Layer-1 attention is driven by the LayerNorm bias, not by the query.** `|ln1_b.1|/|ln1_w.1|` is 0.30, versus 0.09 in layer 0. The query-independent key term is 1.4–2.1 times the token-token term in every layer-1 head. All six layer-1 query directions are mutually similar (|cos| 0.5–0.67). Layer-1 heads therefore look like fixed key-class selectors, not query-specific matchers.
- **No induction-style circuit visible.** Layer-1 queries receive almost no composition from earlier heads (≤0.11). I see no query-specific key matching of the kind an induction head needs. Layers 2–3 are distributed (participation ratios 20–55) and I cannot assign them clearly.
- **Caveat.** The estimates above use LayerNorm gains as stand-ins for normalized inputs. They are weight-norm arithmetic, not forward passes.

**Heads**

- L0H0: unclear. Moderately low-rank QK (participation ratio 5.1, Frobenius 11.1), moderate OV (Frobenius 7.9). No clear signature.
- L0H1: unclear. Rank-1 QK (top singular value 6.7, participation ratio 1.6) and rank-1 OV (top 5.7). Sharp selector, but I cannot tell previous-character from class selection without positional weights.
- L0H2: unclear. Rank-1 QK (top 4.35) and rank-1 OV (top 3.94); same family as H1 and H4. Feeds layer-1 keys (0.36–0.39).
- L0H3: broad. Only high-rank layer-0 QK (Frobenius 34, participation ratio 23, token-token term 0.70 versus about 0.1–0.3 for the other heads). Symmetric fraction 0.43 argues against same-character matching.
- L0H4: broad, weak. Very small QK (Frobenius 5.1, token-token term 0.09) gives near-uniform attention; its OV is small (Frobenius 3.1), so its influence is minor.
- L0H5: broad. Near-uniform attention over the prefix (QK Frobenius 1.68) with a rank-1 OV that writes a running mean of one scalar. Strongest composition into layer-1 keys (0.41–0.50).
- L1H0: unclear, bias-driven. Key term ratio 2.01; shares the query direction with the other layer-1 heads; keys read L0H5 (0.47).
- L1H1: unclear, bias-driven. Key term ratio 2.00; keys read L0H5 (0.49).
- L1H2: unclear, bias-driven. Key term ratio 1.71; keys read L0H5 (0.46).
- L1H3: unclear, bias-driven. Key term ratio 1.89; keys read L0H5 (0.49).
- L1H4: unclear, bias-driven. Key term ratio 1.43 (least bias-driven of layer 1); keys read L0H5 (0.41).
- L1H5: unclear, bias-driven. Key term ratio 2.09; keys read L0H5 (0.50).
- L2H0: unclear. Key term ratio 1.24; keys read L0H5 (0.38); queries get little composition.
- L2H1: unclear. Distributed QK and OV (OV participation ratio 36.8).
- L2H2: unclear. Distributed (OV participation ratio 29.9).
- L2H3: unclear. Key term ratio 0.65; distributed.
- L2H4: unclear. Key term ratio 1.04; OV top singular value 5.2.
- L2H5: unclear. Distributed (OV participation ratio 38.0).
- L3H0: unclear. High-rank QK (participation ratio 45); key term ratio 0.25, so content-driven.
- L3H1: unclear. Strong writer (OV top singular value 11.5); content-driven.
- L3H2: unclear. Content-driven (key term ratio 0.34); OV top singular value 10.4.
- L3H3: unclear. Most distributed QK (participation ratio 54), large token-token term (1.8), but no clear type.
- L3H4: broad. Smallest layer-3 QK (Frobenius 10.0, token-token term 0.63, so fairly flat attention) paired with the largest OV (Frobenius 68, top singular value 29): a flat average of a feature written with large magnitude.
- L3H5: unclear. Distributed QK (participation ratio 43), content-driven (key term ratio 0.30).

**Reasoning**

The clearest structure is broad averaging (L0H5, feeding every later layer's keys) plus bias-driven key selection in layer 1. A copy or induction circuit would show up as query-specific key matching in layers 1–2, fed by a previous-character writer. I find no such matching. As-is Python would be expected to develop strong copy circuits, because identifiers and keywords repeat constantly. As-is English also benefits from copying names and repeated words. Shuffling within each line removes the within-line order that previous-character and copy circuits depend on. What remains useful is a bag-of-characters statistic over the line, which is what a broad averaging head computes. This favours shuffled text, though the evidence is weak.

For the corpus, English Wikipedia has long paragraph-length lines, where a bag-of-letters within a line needs broad averaging over many characters, and it has a stable letter-class structure (vowel and space density) that a running mean can track. Romaji is vowel-heavy and would be a plausible second choice, but its strongest regularities are order-based, so shuffling would hurt it more. Python has space-dense text and indentation effects, and I would expect more copy circuits than I see here, so it ranks last. This is a low-confidence judgement.

corpus: english
order: shuffled
probabilities: python=0.25 romaji=0.30 english=0.45; as is=0.35 shuffled=0.65
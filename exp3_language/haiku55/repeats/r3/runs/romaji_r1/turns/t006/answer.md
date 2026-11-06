**Observations**

- **A broad, scalar "channel" in layer 0.** L0H5 has almost no QK (`QK_s1=0.032`, `|W_q|=2.63`), so its attention is nearly uniform over the causal context. Its OV map is rank-1 (`OV_s1=16.3`, 75% of energy) and writes almost only to dim 21 (`0.86`). L0H1, L0H2 and L0H4 are also rank-1 and write the same channel (dims 39, 58, 99, 21, 184): `cos(L0H1,L0H2)=0.98`, `cos(L0H1,L0H4)=0.92`. Their symmetric QK fractions (0.76, 0.80, 0.72, against a random baseline of 0.707) suggest similarity-weighted averaging over earlier positions. Their input dims (184, 180, 99, 39) overlap their output dims.
- **A full-rank, asymmetric head in layer 0.** L0H3 is the only layer-0 head with a below-random symmetry (`QKsym=0.68`), two comparable QK singular values (0.24, 0.22), and a dense OV map (participation ratio 32.5). Its value output feeds all six layer-1 value inputs (`V-comp` 0.10–0.11) and the layer-0 MLP (0.11), the largest downstream composition in the network. Its key composition with layer-1 keys is at baseline (0.06), so it does not prepare an induction circuit.
- **Layer 1 matches on the channel.** All six layer-1 heads have sharp QK (`s_1` 1.06–1.19), with query and key both loading on dims 99, 58, 21, 39, the same dims as the layer-0 channel. Their keys receive the channel from L0H1/2/4/5 (`K-comp` 0.3–0.5, against a 0.05 random baseline). Their OV maps are full rank (participation ratio 33–37).
- **No induction composition.** No full-rank layer-0 head feeds any layer-1 key (L0H0 0.03, L0H3 0.06), so the usual previous-token-to-key induction path is absent.
- **Large LayerNorm biases in layers 1–2** on dims 39 (−1.57 / −1.20), 58 (+1.37 / +1.33) and 99 (−1.34 / −1.66) mean the attention inputs in those dims are mostly constant offsets.
- **Late heads** write the same channel. L3H1 (output dim 21, `0.77`) and L3H4 (dim 21, `0.58`) are concentrated on it.

**Heads**

- L0H0: unclear. Full-rank OV, similarity-type QK (sym 0.76, s1 0.25), weak downstream composition (≤0.06, MLP0 0.05).
- L0H1: broad. Rank-1 channel writer (top-direction energy 0.72), symmetric QK (0.76), K-comp 0.2–0.5 into layers 1–3 keys.
- L0H2: broad. Same channel as L0H1 (|cos| 0.98), most symmetric layer-0 QK (0.80), weak QK norm (s1 0.10).
- L0H3: previous. Asymmetric QK (0.68), full-rank OV, strongest value and MLP composition in the network (0.10–0.11), no key composition. Moderate confidence, since the positional part of the QK cannot be read without the position embeddings.
- L0H4: broad. Rank-1 channel writer (cos 0.92 with L0H1), QK s1 0.08.
- L0H5: broad. Near-uniform attention (QK s1 0.03) and rank-1 OV writing dim 21 (s1 16.3). Strongest key composition in layer 1 (0.48–0.51).
- L1H0: unclear. Sharp content matching on channel dims (QK s1 1.19), full-rank OV; keys read the channel, values read L0H3 (V-comp 0.11). Matches earlier similar characters, but no positional shift and no induction path.
- L1H1: unclear. Same profile as L1H0 (QK s1 1.15).
- L1H2: unclear. Same profile as L1H0 (QK s1 1.18).
- L1H3: unclear. Same profile as L1H0 (QK s1 1.19).
- L1H4: unclear. Same profile as L1H0 but the weakest sharpness in layer 1 (QK s1 1.06).
- L1H5: unclear. Same profile as L1H0 (QK s1 1.15).
- L2H0: unclear. QK s1 0.69 on channel dims (99, 39, 58 / 21, 99, 39, 58), full-rank OV.
- L2H1: unclear. QK s1 0.58, partly on channel dims, full-rank OV.
- L2H2: unclear. QK s1 0.52, channel dims 99, 39, 58 / 21, 39, 99.
- L2H3: unclear. QK s1 0.50, mixed dims, not clearly the channel.
- L2H4: unclear. Sharpest layer-2 head (QK s1 0.82) on channel dims 99, 39, 58 / 21, 99, 58.
- L2H5: unclear. QK s1 0.62, channel dims 99 / 21.
- L3H0: unclear. QK s1 0.44, query on dim 99, key on dim 21 (channel), full-rank OV.
- L3H1: unclear. QK s1 0.35 on channel dims. Its OV output is concentrated on dim 21 (0.77), so it writes the channel.
- L3H2: unclear. QK s1 0.38, query on 99/39, key on 21 (channel).
- L3H3: unclear. Symmetric QK (0.78), dims off the channel (142, 223, 189), so similarity-based.
- L3H4: broad. Weakest QK in layer 3 (s1 0.24, flat attention), with a large output (`OV_s1` 21) concentrated on dims 21 and 39.
- L3H5: unclear. QK s1 0.45, query on 99/188, key on 21/39.

**Reasoning**

- Previous-character dependence is strong. L0H3 is asymmetric and full-rank, and its value output is read by all of layer 1 and by the layer-0 MLP. This fits a model that predicts mainly from the previous one or two characters, which is what the bigram-like statistics of normal text demand.
- A shuffled-within-line corpus would make the previous character nearly uninformative (the next character is close to exchangeable within a line), so there would be little reason for a large previous-character head whose main consumer is the MLP. That makes "as is" the more likely order.
- Python would be expected to produce induction circuits, since identifiers repeat heavily and the previous-character head would feed layer-1 keys. None appear, which argues against python.
- The network instead builds running context statistics (the scalar channel from the uniform and similarity-weighted averages) and matches on them. This favors natural-language-like text, with romaji's strong consonant–vowel alternation (which favors the previous-character path) slightly ahead of English. The margin is small.

corpus: english
order: as is

probabilities: python=0.25 romaji=0.35 english=0.40; as is=0.85 shuffled=0.15
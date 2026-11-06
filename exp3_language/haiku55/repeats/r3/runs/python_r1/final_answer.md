**Observations**

- Two layer-0 heads are almost uniform causal averagers. L0H4 has logit spread 0.01, and L0H0 has 0.16. Their OV outputs are dominated by one direction (top singular value holds 0.53 and 0.63 of the energy). Later keys read these averages heavily: L0H4 and L0H0 K-composition is 0.31–0.46 into layer-1 keys, 0.13–0.24 into layer-2 keys, and 0.08–0.12 into some layer-3 keys. The keys therefore carry running prefix statistics (letter or space density so far), not identities of recent characters.
- The sharp, rotational layer-0 heads are L0H5 (rotational fraction 0.76, 22 complex eigen-pairs, self-including with trace +1.13) and L0H1 (rotational fraction 0.65, self-avoiding with trace −1.27). Their outputs feed the queries and values of layer 1 (V-composition from L0H5 up to 0.14, Q-composition about 0.09). The layer-1 MLP reads the top-4 output directions of L0H5 at 5.95× chance. That indicates a small number of local features are used, not a rich set of bigram features.
- No local head is K-composed into any later key. Their composition with layer-1 and layer-2 keys sits at baseline (about 0.04–0.08), while the broad heads sit at 0.3–0.46. No head shows the previous-token → key → copy pattern that induction needs.
- Layers 1–3 are sharp and not broad. Layer-1 heads have logit spread 1.8–2.2 and strongly negative self-trace (−0.8 to −1.25). Layer-2 and layer-3 QK spectra look close to random (about 50–56 of 64 eigen-pairs complex), and their OV outputs are high-rank (top energy 0.04–0.18). Layer-2 and layer-3 keys do not read any layer-1 head's output (composition ≤ 0.075).

**Heads**

- L0H0: broad. Logit spread 0.16 (near-uniform), rank-1 OV (0.63), K-read by layer-1 keys (0.32–0.34).
- L0H1: previous (low confidence). Sharp and rotational (0.65), self-avoiding (trace −1.27), MLP reads its top-4 directions 1.9–2.0×. No key composition.
- L0H2: broad (weak). Logit spread 0.25, real-spectrum content-matching QK, OV top energy 0.31.
- L0H3: local (weak). Logit spread 0.34, self-avoiding (trace −0.80), weak rotation. Low confidence.
- L0H4: broad. Logit spread 0.01 (exactly uniform), OV top energy 0.53, strongest key composition into layer 1 (0.43–0.46), strongest layer-0 MLP read (2.5×).
- L0H5: local. Logit spread 1.37, most rotational head, self-including (trace +1.13). Its outputs are read by layer-1 queries and values, and the layer-1 MLP reads its top directions at 5.95×.
- L1H0: unclear. Logit spread 0.91, keys from the broad heads (0.31–0.34), queries from L0H2 (0.098).
- L1H1: unclear. Logit spread 2.24, self-avoiding (trace −1.25), keys from L0H4 (0.46), queries from L0H5 (0.09).
- L1H2: unclear. Logit spread 1.75, self-avoiding (trace −0.98), keys from L0H4 (0.44).
- L1H3: unclear. Logit spread 1.86, self-avoiding (trace −0.87), keys from L0H4 (0.46), layer-1 MLP reads its top-4 2.6×.
- L1H4: unclear. Logit spread 1.77, self-avoiding (trace −0.78), keys from L0H4 (0.45).
- L1H5: unclear. Logit spread 2.07, self-avoiding (trace −1.18), keys from L0H4 (0.43).
- L2H0: unclear. Logit spread 2.89, high-rank OV (0.05), keys from L0H4 (0.17).
- L2H1: unclear. Logit spread 2.75, self-including (trace +1.31), keys from no head above baseline.
- L2H2: unclear. Logit spread 3.97, high-rank OV (0.04), keys from L0H4 (0.24).
- L2H3: unclear. Logit spread 2.80, keys from L0H4 (0.24).
- L2H4: unclear. Logit spread 3.12, keys from L0H4 (0.22).
- L2H5: unclear. Logit spread 2.34, keys from L0H4 (0.14).
- L3H0: unclear. Logit spread 2.94, keys from L0H4 (0.08).
- L3H1: unclear. Logit spread 2.40, self-including (trace +1.33), no key composition above baseline.
- L3H2: unclear. Logit spread 2.92, keys from L0H4 (0.12).
- L3H3: unclear. Logit spread 1.49 (lowest in layer 3), OV top energy 0.15, no key composition above baseline.
- L3H4: unclear. Logit spread 2.45, keys from L0H4 (0.10).
- L3H5: unclear. Most self-matching QK (trace +3.8, most symmetric), but no induction-style composition (keys at baseline). Same-character attention is possible, copying is not evident.

No head meets the copy criterion.

**Reasoning**

The network's keys are built mainly from running prefix averages, and its only local signal is a small number of sharp features from L0H5 and L0H1. There is no induction circuit, so the network gains little from repeated character sequences. That fits training on the shuffled text better than on the original text, where repeated words and identifiers would reward copy heads in layer 1. For shuffled text, what remains predictable is letter and space density per context and the rule that a space is never followed by another space. That matches the broad heads and the single local feature.

For the corpus, the evidence is weak. The dominant broad-head features probably track space density. In the python normalization, punctuation and indentation become spaces, so space density varies a lot between lines. Short python lines would also make line-length tracking useful, consistent with the sharp positional heads. English paragraphs and romanized Japanese would need that less. I favor python, but english and romaji remain plausible.

corpus: python
order: shuffled
probabilities: python=0.38 romaji=0.28 english=0.34; as is=0.35 shuffled=0.65
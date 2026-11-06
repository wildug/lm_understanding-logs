**Observations**

*Layer 0*
- In four of the six layer-0 heads (H0, H1, H4, H5), the query/key weights are essentially still at their random initialisation.
  - Per-head norms of W_q.0 are [3.31, 3.09, 30.82, 6.82, 3.97, 3.19] and of W_k.0 are [4.18, 3.66, 28.3, 7.24, 5.0, 3.8]. Random init gives about 3.14.
  - ln1_w.0 is small (mean 0.24).
  - The QK products (W_q·diag(ln1_w))ᵀ(W_k·diag(ln1_w)) have norms 0.4, 0.2, 32.6, 3.2, 0.9 and 0.6. So in those four heads attention is almost uniform over the whole context.
  - Their output-value maps are nearly rank 1–2 (H0 singular values 8.07, 3.33, 2.1, 0.67…). All four read and write the same direction (cosine 0.95–0.99).
  - That direction lies in the main positional plane used by H2 (projection 0.92 and 0.84). It is never read by value or MLP weights (0.01–0.02, below the 0.05 chance level).
  - Every key in layers 1–2 reads it 13–76 times above chance, and the query-bias key preference is 86–90 % made of it. I read this as a "start of window" attention-sink signal.
- L0H2 behaves like a relative-position head.
  - Its queries and keys read the same 24-dimensional subspace (principal cosines ≥ 0.9).
  - Its QK matrix is fairly normal, with rotation-like complex eigenvalues: 5.06±6.51i, −1.84±7.48i, 2.67±7.0i, −6.23±2.67i, and −6.53 at 180°.
  - Its value side reads a different, token-like subspace, with a high-rank OV (singular values 0.79…0.30 over about 20 dimensions).
- MLP0 mostly reads that token subspace (principal cosines 0.81, 0.77, 0.75…) and hardly the positional one (≤ 0.3). Only about 300–440 of its 1536 neurons are trained.

*Later layers*
- No head after layer 0 reads the positional subspace in its queries or values (enrichment ≤ 1.0). So no position or distance information is carried past layer 0 except the sink signal.
- **Induction circuit.** Combine L3H1's QK with L0H2's output (query = current token, key = previous token).
  - Measured in the token subspace, this gives trace/‖·‖ = +3.15, with 96 % of the eigenvalue mass positive and real, meaning "query token = token before the key".
  - The next strongest head scores ≤ +0.75. Its own token–token form is only +0.59.
  - L3H1's values read the token subspace, and its OV writes 48 % of its energy into the logit subspace (chance 7 %).
- **Layer-1 heads.** The six heads are near-identical.
  - Their token–token QK form is negative (trace/‖·‖ −1.7 to −2.7), i.e. they avoid the current character.
  - Their values read L0H2's output 4–9 times above chance.

*Output side*
- Singular values of W_proj.3: 23 large (26.3 down to 10.4), then 5 medium (8.35, 8.06, 7.91, 7.46, 7.17), then 5.83 and 4.07, then a bulk at about 3.2.
- L3H1's OV shows the same pattern: 24 strong (10.6 down to 5.2) plus 5 medium (4.3 down to 3.3).
- The two medium groups are aligned (cosines 0.81, 0.79, 0.74, 0.72). So about 28–29 output tokens are actively predicted, about 4–5 of them rare.

**Heads**
- L0H0: broad – untrained QK gives near-uniform attention; rank-1 OV averages the positional plane (sink signal).
- L0H1: broad – same as H0.
- L0H2: previous – sharp, rotation-like positional QK; token-reading OV; its output feeds the keys of the induction head.
- L0H3: local – weak positional QK (top real eigenvalue 2.09, same plane), so a soft recency average of a few token features.
- L0H4: broad – same as H0.
- L0H5: broad – same as H0.
- L1H0: broad – keys read the sink signal 65 times above chance; avoids the current character (token form −1.70); averages previous-token features.
- L1H1: broad – same pattern (69×, −2.12).
- L1H2: broad – same pattern (75×, −2.70).
- L1H3: broad – same pattern (72×, −2.24).
- L1H4: broad – same pattern (76×, −2.36).
- L1H5: broad – same pattern (75×, −1.98).
- L2H0: broad – sink-keyed (23×), avoids the current token (−0.83).
- L2H1: unclear – sink-keyed (13×); matches the query's previous token to the key token (+1.36).
- L2H2: broad – sink-keyed (23×), token form −0.78.
- L2H3: broad – sink-keyed (27×), token form −1.26.
- L2H4: broad – sink-keyed (25×), token form −1.07.
- L2H5: broad – sink-keyed (24×), token form −1.06.
- L3H0: unclear – positive self-similarity QK (trace 27); matches current/previous-token features but has no induction form (−0.25).
- L3H1: copy – the clean induction head (+3.15, 96 % positive); copies the key's token into the logit subspace.
- L3H2: broad – sink-keyed (12×), weak content.
- L3H3: broad – sink-keyed (15×), weak content.
- L3H4: broad – sink-keyed (8×), weak content.
- L3H5: broad – small QK (‖A‖ 6.7, no sink); the largest OV (45), writing into the logit space, so a bag-of-context cache.

**Reasoning**

*Order.* A previous-character head plus an induction head that keys on it only pays off if character order inside lines is real. With shuffled lines the useful statistic is the bag of characters in the line, so I would expect only broad heads and no "current token = previous token at key" matching. So the text was used **as is**.

*Corpus.* About 28 output dimensions are actively used (23–24 strong plus about 4–5 rare), all copied by the induction head.
- **Romaji (unlikely):** Hepburn romaji effectively has about 24 symbols (no l, q, x, practically no v), which would leave about 4 of those dimensions unused.
- **Python (unlikely):**
  - Its newline would be a major token, and only q, j and z are rare letters.
  - Python with kept indentation needs counting of spaces from the newline, but no head transports position beyond layer 0.
  - There is only one induction head, in the last layer, whereas highly repetitive code should favour several.
- **English (fits best):** about 24 common symbols plus the rare z, q, x, j (and newline, since Wikipedia lines are long paragraphs). The mechanism also fits ordinary prose: previous character, a window-start sink, broad context heads, and one induction head.

This corpus judgement rests on singular-value counts and is moderate, not certain.

corpus: english
order: as is
probabilities: python=0.22 romaji=0.18 english=0.60; as is=0.92 shuffled=0.08
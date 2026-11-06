**Observations:**
- **Layer-0 attention.** Five of the six L0 heads have almost no QK structure (H0, H1, H3, H4 and H5 have effective QK Frobenius norms of 0.03–0.4 after folding in ln1_w). Their attention is therefore close to uniform over the window.
  - H0 and H5 have large OV top singular values (about 8.1 and 8.3, with a few weaker directions) and write mainly into residual dim 222 (and 78).
  - Layer-1 W_k reads these outputs strongly: K-composition is 6.3–7.9 times the random level for every L1 head.
- **L0H2 is the one sharp head.** W_q has norm 30.8 and W_k 28.3, and its effective QK singular values are flat at about 1.4 over many directions.
  - The Q and K row spaces coincide (principal cosines 1.0).
  - The restricted QK matrix has eigenvalues of modulus about 1 at conjugate angles ±0.57, 0.91, 1.22, 1.82, 2.76 and π.
  - It correlates 0.87 with a pure rotation by one step (R0^δ at δ=1) and about 0 with every other shift. This is a one-step shift in position space, i.e. a previous-character head.
- **L3H1 is the clearest copy head.** The same-content trace of its QK matrix is 17.6, against about 0–3 for most heads.
  - Its K reads the output of L0H2 with a positive trace of 9.5, which is the signature of induction (key = previous character, query = current character).
  - It also reads L2H1 (8.1) and L1H2/L1H3 (about 5.6).
  - L3H0 is a weaker same-content matcher (trace 7.8) without a previous-token source.
- **Remaining heads.** L1 and L2 heads have similar, mid-sized, high-rank QK. They read the broad-average features rather than the L0H2 position subspace (only 1–5% of their QK energy lies in it), so they look broad and context-driven. The L3 heads other than H0/H1 have tiny QK (0.26–0.5) and large OV (norm 15–18), which is typical of near-uniform "context cache" heads.
- **Output side.** W_proj.3 has 23 strong singular values (26 down to 10), then 5 weaker (8.4–7.2), then a drop to 5.8 and 4.1. That is consistent with about 28 logit directions and says little about the corpus.

**Heads:**
- L0H0: broad. QK ≈ 0.05, near-uniform averaging, OV top sv 8.1 into dim 222.
- L0H1: broad. QK ≈ 0.02, OV top sv 5.7, same output dims as H0.
- L0H2: previous. Sharp QK with rotation spectrum of modulus ≈ 1, correlation 0.87 with a one-step shift, and it is the K-source of the L3H1 induction head.
- L0H3: broad. Weak, content-gated QK (real eigenvalue 0.26, sv 0.36); it is not sharply positional.
- L0H4: broad. QK ≈ 0.1, OV top sv 3.4.
- L0H5: broad. QK ≈ 0.08, OV top sv 8.3, twin of H0.
- L1H0: broad. It reads L0 broad-head outputs (K-composition 7.2), has low effective QK (sv 0.6) and uses no position subspace.
- L1H1: broad. Same pattern as L1H0 (sv 0.9, K-composition 7.4).
- L1H2: broad. Same pattern (sv 1.0, K-composition 7.7).
- L1H3: broad. Same pattern (sv 0.9, K-composition 7.6).
- L1H4: broad. Same pattern (sv 0.95, K-composition 7.8).
- L1H5: broad. Same pattern (sv 0.9, K-composition 7.7).
- L2H0: broad. High-rank, flat QK (sv 0.7 to 0.5) with no previous-token K-source (trace ≈ 0).
- L2H1: unclear. It has the smallest QK of layer 2 (sv 0.53) and no identifiable structure.
- L2H2: broad. Flat QK (sv 0.6) and a trace with L0 sources of about 3, but no L0H2 link.
- L2H3: broad. Flat, high-rank QK with no previous-token or same-content signature.
- L2H4: broad. Flat, high-rank QK with no previous-token or same-content signature.
- L2H5: broad. Flat, high-rank QK with no previous-token or same-content signature.
- L3H0: copy. Same-content QK trace 7.8, moderate evidence, no previous-token K-source.
- L3H1: copy. Induction head: same-content trace 17.6, K-trace 9.5 from L0H2, and K reads of L1H2/L1H3 and L2H1.
- L3H2: broad. Tiny, flat QK (sv 0.47) with a large OV.
- L3H3: broad. Tiny, flat QK with a large OV.
- L3H4: broad. Tiny, flat QK with a large OV; its same-content trace is only 2.5.
- L3H5: broad. QK is the smallest in the network (sv 0.26) with a very large OV (norm 18).

**Reasoning:**
- **Order.**
  - A sharp, norm-30 previous-character head in layer 0 only makes sense if the order of characters inside a line carries information.
  - A K-composition path from that head into an induction-style head in layer 3 only makes sense if earlier text recurs in order.
  - Training on shuffled lines would leave no use for a one-step shift or for induction, since shuffled lines never repeat sequences, so the order is "as is".
- **Corpus.**
  - The weights cannot be mapped to letters because the input and output layers are hidden, so the corpus call is weak.
  - Python text offers the most exact repetition, which fits a strong context-matching copy head in L3.
  - Python also has indentation runs, which fit same-content matching heads such as L3H0.
  - English is almost as plausible, because names and words repeat and there are many broad bag-of-characters heads.
  - Romaji is the least favoured. Syllable structure would suggest more positional or local heads than the single sharp L0H2.
  - I found no weight-level feature that separates the three cleanly.

corpus: python
order: as is
probabilities: python=0.40 romaji=0.27 english=0.33; as is=0.93 shuffled=0.07
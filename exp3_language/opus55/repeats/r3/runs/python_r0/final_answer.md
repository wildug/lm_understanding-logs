**Observations:** 
- **Uniform head in layer 0.** L0H4 has an essentially zero query-key matrix (largest singular value × 384 is only 1.7, against 34–231 for the other L0 heads), so it attends uniformly. Its OV map is the largest in L0: rank about 2, singular values 13.9 and 9.7. It reads only position-type input directions (96% in the positional subspace, 3% in the token subspace).
- **Two sharp positional heads in L0.** L0H5 and L0H1 have high-rank query-key maps, rotation-like and almost entirely positional on both sides (positional-to-positional fraction 0.92 and 0.91).
  - L0H5's eigenvalues: 132@53°, 79@57°, 68@29°, 65@78°, 56@106°, 53@87°, 50@110°.
  - On the same eigenvectors, L0H1's phases are about 2–2.4 times larger (57°→137°, 55°→129°, 106°→230°, 110°→231°). So L0H5 looks like offset 1 and L0H1 like offset 2.
  - Their value maps carry a shared token subspace of about 21–23 dimensions (L0H1's OV singular values drop after index 22: 0.44 → 0.36).
- **Induction structure.** I projected key-side composition through L0H5 onto that token subspace. It is identity-like (normalized trace about 0.6, all eigenvalues positive and real, about 0.2–0.5) for L2H1, L3H1 and L3H5. It is negative for L2H2 (−0.40). Composition with L0H1 is near zero.
  - The value maps of L3H1, L3H5, L2H1 and L3H0 all correlate positively with each other (0.73, 0.44, 0.36, …).
  - L3H1 and L3H5 put 33% of their output energy into the output-vocabulary subspace, against a 7% baseline.
- **Layer 1 is driven by positional averages.** All six L1 keys read the outputs of L0H4 and L0H0 (composition about 0.3–0.5, baseline 0.05). Their query-independent key preference reaches up to about 60 logit units, about 90% of it along those positional-average directions. All six also have a negative same-token term (about −0.5).
- **Vocabulary size.** I zeroed the 8 outlier residual dimensions (273, 123, 146, 307, 17, …) in W_proj.3. What remains has exactly 28 strong singular values (20.1 down to 7.9), then 4.1, then a noise floor of about 2.9. The copy heads write 2–7× baseline into all 28 of these directions and about 1× beyond. So all 28 characters are actively predicted.

**Heads:**
- L0H0: broad – rank-2 query-key map (34, 26); query positional, key a token class plus position; value reads the same positional directions as L0H4 (overlap 0.97).
- L0H1: local – sharp positional head about 2 characters back (phases about twice L0H5's); value carries token identity.
- L0H2: local – positive real eigenvalues (35@0°, 21@0°) in positional space, so it favours nearby positions; value reads tokens (0.66).
- L0H3: broad – low-rank (63, 54, 31) with a negative real eigenvalue; value reads positional directions.
- L0H4: broad – query-key map ≈ 0, so uniform attention; outputs a running-average position signal.
- L0H5: previous – high-rank rotation query-key map; its output is matched identity-like by the induction heads.
- L1H0: broad – keys set by the L0H4/L0H0 averages (weaker head, bias about 16).
- L1H1: broad – same pattern, key bias about 62; value reads L0H5/L0H1 outputs.
- L1H2: broad – same, bias about 43.
- L1H3: broad – same, bias about 53.
- L1H4: broad – same, bias about 49.
- L1H5: broad – same, bias about 48.
- L2H0: broad – positional-average key bias about 13; no token matching.
- L2H1: copy – composition with L0H5 of 0.61; value map correlates with L3H5's (0.44).
- L2H2: unclear – anti-induction (−0.40) and anti-same-token (−0.48).
- L2H3: broad – positional-average key bias about 18.
- L2H4: broad – positional-average key bias about 20.
- L2H5: unclear – weak, unstructured.
- L3H0: copy – weak match with L0H5 (0.28); value map aligned with the other copy heads; recency bias.
- L3H1: copy – match 0.58; writes into all 28 vocabulary directions.
- L3H2: unclear.
- L3H3: unclear – writes mostly outside the vocabulary subspace (a norm or scale role).
- L3H4: unclear – weak match (0.18).
- L3H5: copy – match 0.62, plus a same-token term (+0.31), strong recency; 33% of its output goes to the vocabulary subspace.

**Reasoning:**
- **Order.** A sharp previous-character head and a 2-back head in layer 0, then induction heads that match the current character against L0H5's output and write token predictions, only make sense if character order within lines is intact. In shuffled lines only the bag of characters in the line is informative, so offset heads and induction would not be learned. So: as is.
- **Romaji is unlikely.** The output side uses 28 vocabulary dimensions, and the copy heads write uniformly into all of them. Hepburn romaji never uses l, q, v or x, which would leave only about 23–24.
- **Python over English (weak).** Of the 12 heads in layers 2–3, five match induction-style and one is anti-induction. Very few heads are local, and many are broad context aggregators. The main copy head also has recency and a "repeat the current character" term, which fits runs of indentation spaces. All of this suits repetitive code more than encyclopedia prose. I found no decisive single sign, so this is a lean, not a firm call.

corpus: python
order: as is
probabilities: python=0.55 romaji=0.08 english=0.37; as is=0.88 shuffled=0.12
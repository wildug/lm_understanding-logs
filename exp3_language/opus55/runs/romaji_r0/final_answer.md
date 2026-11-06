**Observations**

- **No sharp previous-token head is missing.** L0H3 has a large, high-rank QK (‖QK‖=5.6, effective rank 29). Its leading eigenvalues are complex pairs at moderate angles: 1.53@±44°, 1.13@±39°, 1.09@±46°, 1.07@±51°, 1.05@±61°, then 0.94@±84°, 0.50@±123°, 0.39@±159°. That rotation pattern is what relative-position (offset) attention looks like in positional planes.
- **L0H3 reads position in QK and tokens in V.** Its QK lives in one subspace (Q3/K3 overlap 0.80). Its value-input subspace is largely separate (0.21–0.24).
- **L0H0 is a weaker positional head that also moves tokens.** QK: 0.63, 0.39 real eigenvalues, plus 0.59@37° in L0H3's main plane. Its values read the token subspace (0.94 for the top directions).
- **L0H1, H2, H4 and H5 form a family.** Each has a rank-1 QK with a negative eigenvalue (−0.50, −0.45, −0.12, −0.04). Each OV has rank about 2, and all four write the same 2-D subspace F (top-2 output overlaps 0.8–0.98). Their values read L0H3's top positional plane (overlap 0.90). So they report the phase of the position of the keys they attend to.
- **F is used by the keys of almost every later head.**
  - K-composition of these heads with all L1 heads is 0.31–0.50 (baseline about 0.04), and 0.18–0.40 with L2.
  - 42–48% of each L1 head's QK energy is on the 3-D key subspace F.
  - The query-independent key preference from the LN bias has |r|≈30, versus a top QK singular value of about 9.5, and is 92% inside F.
- **L1 heads** read L0H3's output on the query side (14–22% of QK energy, baseline 7%). Their same-token score is strongly negative (−0.66 to −0.85).
- **L3H3 is an induction/copy head.**
  - Matching the query's current token against the key's L0H3-moved previous token gives a positivity score of +0.91 (random 0.02).
  - Its QK eigenvalues are almost all real and positive (trace 46.6).
  - Its OV is large (‖OV‖=37.5) and writes into the logit subspace (12–14% per direction, versus 5% baseline).
- **The output side has about 24 clean dimensions.** W_proj.3 singular values, after removing outlier coordinates: 21 values from 22 down to 10.9, then three at 8.7–8.1, then two outlier-concentrated directions (5.8, 5.2) and one at 4.5, then the bulk at ≤3.6. The copy map from token input to these clean logit directions has 23 strong dimensions and then a cliff (1.03 → 0.48).
- **The input side has about 27 token dimensions.** MLP0's input, after removing the positional and L0-output subspaces, shows 27 dimensions before a drop (…4.67, 4.35 | 3.70). This count stays at 27 for every exclusion setting I tried.

**Heads**

- L0H0: local – positional QK peaking 1–3 positions back; values carry token identity.
- L0H1: local – sharp rank-1 positional/landmark head; outputs the position phase of a recent landmark token (F).
- L0H2: local – same family as L0H1, slightly softer.
- L0H3: previous – high-rank rotation QK on positional planes; carries the previous character; feeds L1 queries and L3H3 keys.
- L0H4: broad – weak rank-1 version of the F family.
- L0H5: broad – almost zero QK (top singular value 0.26) with a huge OV (18.8); near-uniform average of position (F).
- L1H0: local – offset profile peaks at Δ=2; key bias through F; query uses current and previous character; avoids same-token keys.
- L1H1: local – peak Δ≈2; same pattern as L1H0.
- L1H2: local – peak Δ≈2–3 (with an alias at 10); same pattern.
- L1H3: local – peak Δ≈1–2; same pattern.
- L1H4: local – peak Δ≈2; same pattern.
- L1H5: local – peak Δ=1–2; same pattern.
- L2H0: local – peak Δ≈1–4; key bias through F; little token matching.
- L2H1: local – peak Δ≈1–2.
- L2H2: local – peak Δ≈2–4.
- L2H3: unclear – weak positional structure, low composition with anything.
- L2H4: local – peak Δ≈1–2; weak match with the previous-token output (+0.21).
- L2H5: local – peak Δ≈1.
- L3H0: previous – positional profile peaks at Δ=0–1.
- L3H1: unclear – weak QK, no clear structure.
- L3H2: unclear – weak QK, no clear structure.
- L3H3: copy – induction match through L0H3 (+0.91); near-PSD QK; strong writes into logit directions.
- L3H4: broad – small QK (‖QK‖=5) with the largest OV (49) and low-rank output; a context-average head.
- L3H5: local – positional profile peaks at Δ=0–1.

**Reasoning**

- **Order:**
  - Sharp offset attention (L0H3, plus L1/L2 heads with peaks at 1–3 positions) would be useless if characters within a line were shuffled. So would L1 queries conditioned on the previous character.
  - An induction head whose key reads the previous-token output (L3H3) would also be useless on shuffled lines.
  - So the text was used as is.
- **Corpus:**
  - About 27 token dimensions on the input side means all 28 characters are used regularly. That argues against romaji, which has no l, q, v or x.
  - The output profile (21 strong, 3 medium, a few weak) and the copy head's 23 dimensions match English letter frequencies well. English has space plus 20 letters above about 1.1%, then v, k and newline, then rare x, j, q, z.
  - Python would show more medium-frequency letters (y, b, x, k, v, w), a broader copy space, and probably more and earlier induction heads; only one is seen here.
  - The evidence on corpus is weak.

corpus: english
order: as is
probabilities: python=0.2 romaji=0.3 english=0.5; as is=0.9 shuffled=0.1
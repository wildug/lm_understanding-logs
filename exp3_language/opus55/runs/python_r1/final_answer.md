**Observations:**
- **L0H4 averages everything uniformly.** Its query/key weights are almost zero (W_q·W_k/8 Frobenius norm 0.01, bias-driven key term 0.00), so it attends uniformly over the whole prefix. Its value is rank-2 (W_v singular values 2.9, 2.0, then 1.1, 0.58; OV 13.9, 9.7, then 2.5). It reads a 2-D plane P.
- **P is a position plane.**
  - P is the main query/key plane of L0H1 and L0H5. Their top query/key singular vectors lie 0.87/0.94 (H1) and 0.70/0.87 (H5) inside P.
  - P is not read by the token-copying value of L0H1 (overlap 0.002).
  - MLP0 reads it only at chance (0.9×).
  - So L0H4, and L0H0 (OV cosine 0.8 with L0H4), write an "averaged position" plane O4.
  - All L1 keys read O4 at 78–90× chance. L1 query/key energy is dominated by O4×O4 and MLP0-output×O4.
- **L0H5 attends at a sharp, fixed offset.**
  - 58% of its query/key energy lies in a further ~20-dimensional subspace outside P and the token space. Query and key read the same subspace (overlap 0.60).
  - It has many rotation pairs of similar size (1.0–1.7) at angles 29°, 53–57°, 78°, 87°, 101°, 106° and 110°. That is relative-position attention built from many frequencies, which gives a sharp offset.
  - Its value copies character identity: about 25 dimensions, nearly the same subspace as L0H1's value (25 principal cosines above 0.7).
- **L0H1 is a slightly longer offset.** It rotates in the same planes, with angles about 2.3× larger (28.8°→74°, 56.5°→137°, 78°→182°, 100.7°→232°). So it looks about 2–3 characters back. It also copies character identity: raw W_v singular values 2.25 … 1.03 (27 values), then 0.91, 0.74, then the random bulk.
- **About 28 characters are actually used.**
  - The token subspace shared by L0H1's value and MLP0's input has a sharp knee at exactly 27 dimensions (cosine 0.44 at the 27th, 0.22 at the 28th).
  - W_proj.3 has about 28 strong singular values (28.2 … 7.9), then 6.5, 5.3, 4.0, 3.2 and the bulk at 2.8.
- **Induction circuits exist.** I tested the matrix "current token (query) × token copied by L0H5 at the key". Its eigenvalue positivity is +0.89 for L2H1, +0.85 for L3H1 and +0.87 for L3H5.
- **They are order-sensitive.** In the same three heads:
  - "previous token (query) matches key's 2–3-back token" is +0.92, +0.71, +0.93.
  - The reverse direction is only +0.04, −0.06, −0.44.
  - "current token matches key's 2–3-back token" is +0.03, +0.17, −0.19.
  - "previous token matches key's own token" is −0.69, −0.46, −0.59.
  - In other words, the key position j is aligned one step after an earlier occurrence of the current context (i ↔ j−1).
- **Induction is only moderate.** Key composition with the offset heads stays near the random level (0.03–0.08 vs 0.05). Layer-1 heads show no induction. Raw K-composition scores for the induction heads are only slightly above the random baseline.

**Heads:**
- L0H0: broad – query/key nearly zero (top singular value 0.09); value reads the position plane; output overlaps L0H4's (cosine 0.8)
- L0H1: local – rotations about 2.3× L0H5's angles in the shared position planes (≈2–3 back); copies character identity
- L0H2: local – weak query/key, symmetric positive in P (prefers nearby positions)
- L0H3: broad – weak query/key, negative-definite in P (prefers far positions)
- L0H4: broad – query/key ≈ 0, exactly uniform; averages the position plane
- L0H5: previous – sharp many-frequency relative-position query/key; copies character identity; feeds the copy heads
- L1H0: broad – keys read the averaged-position plane (42×); query/key is O4×O4 and MLP0×O4
- L1H1: broad – same pattern (keys 88×)
- L1H2: broad – same (keys 82×)
- L1H3: broad – same (keys 90×)
- L1H4: broad – same (keys 86×)
- L1H5: broad – same (keys 79×)
- L2H0: broad – query/key dominated by position plane O4×O4
- L2H1: copy – current token × key's L0H5 token +0.89, aligned order asymmetry, same-token term −0.25
- L2H2: unclear – O4×O4 plus matching shifted one step (previous token × key token +0.83)
- L2H3: broad – O4×O4 dominated
- L2H4: broad – O4×O4 dominated
- L2H5: unclear – weak structure
- L3H0: unclear – diffuse, weak matching
- L3H1: copy – induction positivity +0.85, aligned order asymmetry
- L3H2: unclear – weak, slightly positional
- L3H3: unclear – diffuse
- L3H4: unclear – diffuse
- L3H5: copy – induction +0.87, previous→2-back +0.93 vs reverse −0.44; also attends to the same token (+0.57)

**Reasoning:**
- **As is, not shuffled.** Shuffling inside lines makes characters within a line exchangeable. That leaves no use for a sharp previous-character head built from many position frequencies, or for a second head at a distinct offset of 2–3. It also gives no reason for heads to prefer "key preceded by the current token" over "key followed by it". All three are clearly present, so the order of the text was kept.
- **Not romaji.** About 27 token dimensions are shared by independent readers, and the last MLP has about 28 strong output directions. That means 28 characters are in real use. Hepburn romaji uses at most 24–25 (l, q and x are essentially absent; v is rare).
- **English rather than Python.** Python code is extremely repetitive, so copying would dominate: I would expect strong induction heads already in layer 1, with strong key composition. Here layer 1 is purely position-driven averaging, and induction appears only as a moderate component of L2/L3 heads. That fits English Wikipedia better. I found no indentation-specific mechanism, but I also could not identify individual characters, so this split is the weakest part of the answer.

corpus: english
order: as is
probabilities: python=0.27 romaji=0.13 english=0.60; as is=0.85 shuffled=0.15
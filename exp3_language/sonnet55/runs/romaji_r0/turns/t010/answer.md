Observations:
- **Sink mechanism.** A few residual dimensions are massive: 21, 39, 58, 99, 184, 383. L0H1, H2, H4 and H5 read dims 184, 180, 99, 39 and write rank-2 outputs into 21, 39, 58, 99 and 184 (OV energy in these dims 94–98%). Their QK is rank 1 and tiny (top singular value 0.03–0.15). L0H5 has a huge rank-1 OV (singular values 16.3 and 8.8). In L1, L2 and L3H0/1/2/5 the dominant singular direction of every key matrix is dim 21 (loading about 0.8–0.9). So these heads default to an attention sink built by layer 0 and attend elsewhere only when the query asks. This is generic and does not separate the corpora.
- **L0H3 is positional.**
  - Its QK has about 22 comparable singular values (0.24, 0.22, 0.20, 0.18, 0.14, …) and cos(Wq, Wk) = +0.33.
  - Its eigenvalues come in complex pairs with phases ±35° to ±160° and large modulus (0.19, 0.14, …), the signature of a shift or lag operator on the position code.
  - Its OV spectrum is flat (about 1.0 for ~10 dims). It writes into the Q and V of all L1 heads, with composition scores of about 1.0 and 1.5. This means previous-character information is passed on.
- **Positional information is not reused.** I took the 44-dim subspace spanned by L0H3's top 22 QK singular directions on each side. L1–L3 Q, K and V read only about 10–25% of their weight energy there, close to the 11.6% random baseline. Later layers are content-based.
- **Induction circuit.**
  - I paired the input and output singular vectors of L0H3's OV with each later head's QK. The statistic is Σ s_k·v_kᵀ·QK·u_k, compared against random pairings.
  - L3H3 reaches z = 13.5 for L0H3 (all other readers have |z| ≤ 4). It is z = 5–6 for L1H0, L1H1 and L1H5.
  - L3H3 also has a positive-definite QK: tr/nuc = 0.41, cos(Wq, Wk) = +0.41, and 0.64 on L0H3's output subspace. It reads every earlier component in both Q and K (composition scores 1.2–1.7), unlike the other L3 heads.
  - This is an induction or copy head. L3H3's Q and K are not sink-based, and its OV is large (Frobenius norm 37).
- **Other heads.** L3H4 has a tiny QK (Frobenius 0.6, flat 0.2) and a very large OV (Frobenius 49), so it is near-uniform averaging. L1 heads have strongly negative same-token QK (tr/nuc ≈ −0.2, −0.6 to −0.75 on the token subspace), so they avoid attending to similar characters.

Heads:
- L0H0: broad. QK is rank 2 with real eigenvalues (0.079, 0.049) and no shift structure. OV is rank about 5, so it is a content-class average, not positional.
- L0H1: broad. Rank-1 QK (sv 0.15, eigenvalue −0.06). It reads massive dims and writes 21/39/58/99, so it is a sink or average head.
- L0H2: broad. Same sink-writing pattern as L0H1 (QK sv 0.10, OV 2.6/1.4).
- L0H3: previous. QK has the shift-like complex spectrum described above, and its output is heavily used by L1 Q and V and by L3H3.
- L0H4: broad. Sink-writing, rank-1 QK (0.08).
- L0H5: broad. QK ≈ 0, so attention is near-uniform. OV is huge and rank 1 into dim 21, which builds the massive activation.
- L1H0: local. The key is the sink; V reads L0H3 at 1.58. It feeds L3H3's key (z = 5.0), so it carries previous-token information.
- L1H1: local. Same profile (z = 4.3 for L3H3, V reads L0H3 at 1.58).
- L1H2: broad. Sink key, anti-self QK, no induction feed (z −0.4).
- L1H3: broad. Same as L1H2.
- L1H4: broad. Sink key, strongest anti-self QK (−0.29 trace), negative z everywhere.
- L1H5: local. Same profile as L1H0 and L1H1 (z = 5.9 for L3H3).
- L2H0: broad. Sink key (dim 21 at 0.9), QK sv 0.69.
- L2H1: broad. Sink-dominated.
- L2H2: broad. Sink-dominated.
- L2H3: broad. Sink-dominated, weakest sink loading (0.81).
- L2H4: local. Sink key, but the highest z with L0H3 in this layer (3.1) and the largest QK (sv 0.82), so some previous-token matching. Evidence is weak.
- L2H5: broad. Sink-dominated.
- L3H0: broad. Sink key (0.7), weak positive trace (0.14), negative induction z (−2.8).
- L3H1: broad. Sink key, small QK.
- L3H2: broad. Sink key, small QK.
- L3H3: copy. Induction z = 13.5 with L0H3, positive-definite QK, reads all earlier components.
- L3H4: broad. QK nearly zero and OV huge, so it is a near-uniform bag-of-characters average.
- L3H5: broad. Sink key, same profile as L3H0/1/2.

Reasoning:
- The network has a sharp previous-token head (L0H3) with a lag-like spectrum. It also has a composition chain (L0H3 → L1 heads → L3H3) with z = 13.5 for a pairing that implements induction.
- That means the text has real sequential order within lines and repeats earlier material. A shuffled-lines network would have no use for a previous-token kernel or an induction circuit. Its heads would be uniform bag-of-letters averagers, and the sink heads would remain. So "as is" is very likely.
- Between the corpora, the discriminating evidence is only the dedicated late induction head and the heavy use of long-context content matching. That fits Python best: identifiers, keywords and indentation repeat within a 128-character window. English also benefits from repeated names and words. Romaji gains less from long copying, because its structure is mostly short CV n-grams.
- The weights do not let me identify tokens, so the corpus call is a moderate-confidence judgement.

corpus: python
order: as is
probabilities: python=0.45 romaji=0.20 english=0.35; as is=0.93 shuffled=0.07
Observations: I did no forward pass. All of this comes from the weight matrices.

- **Layer-0 heads fall into three groups.**
  - L0H2 is the only strongly trained head. Its norms are |Wq|=11.5 and |Wk|=13.3, QK top singular value 11.3, and about 83% of its QK energy lies in a ~16-dimensional position subspace.
  - The eigenvalues of its QK form conjugate pairs spread from about 32° to 157° (moduli 8.25, 7.7, 7.5, 6.8, 6.2, 4.9 …). There is also a large negative real eigenvalue of about −6.5 at 180°. That is a sharp, shift-like positional kernel with an odd offset, so a previous-character head.
  - Its V reads token directions and its OV has an effective rank of about 30, so it carries the previous character's identity.
  - L0H0, H1, H4 and H5 have near-initial-size Wq/Wk (norm 1.1–1.7), QK top singular values of 0.2–0.7, and a rank-3–4 OV with a large top singular value (8.1, 5.7, 3.4, 8.3). Their attention is almost uniform, so they act as running averages over the context. Their V reads mostly the position subspace (energy fraction ~0.55–0.7 against a baseline of 0.04).
  - L0H3 has a rank-1 positive QK eigenvalue of 2.09 along a position-scalar direction (top singular value 2.87, Q and K directions with cosine 0.74). That is a moderate recency bias.
- **Previous-character information is used downstream.** The layer-0 MLP's input weights have little energy on the raw embedding subspace (0.11 against a 0.156 baseline). They read the outputs of L0H2 (composition ratio 1.50) and L0H3 (1.43) preferentially, so the MLP builds bigram and short-n-gram features.
- **Layers 1–3 read no position directly.**
  - Their Q/K/V energy in the position subspace is at the random level (~0.04).
  - L1 keys read the outputs of the broad L0 heads at about 10× the random composition level (L1H0–H5: 9.4–10.9), and L2 and L3H2–H4 read them at 3.4–6.7×.
  - L1 and L2 all six heads look alike. L1 has norms ~6/7.5, QK effective rank ~12 and a negative QK trace. L2 has high-rank QK (effective rank ~50, top singular value ~5).
- **L3H0 and L3H1 are matching heads.** L3H1's QK has positive eigenvalue sum 52 against −1.6, trace/nuclear norm 0.44, and ~59 positive eigendirections. L3H0 has 30.8 against −3.5. Their K reads L0H2 output slightly above random (1.6 for L3H1), which is only weak evidence of a prev-token → match circuit.
- **L3H5 averages broadly.** It has the smallest L3 QK (top singular value 2.1) and the largest OV (top singular value 16.9).
- **No strong classical induction circuit.** The largest K-composition with the previous-token head is only 1.1–1.6.

Heads:
L0H0: broad – near-uniform attention (|Wq|1.43, |Wk|1.09, QK top 0.41), rank-4 OV with top singular value 8.1 reading position.
L0H1: broad – QK top 0.20, the weakest of all heads, rank-4 OV (top 5.7).
L0H2: previous – QK top 11.3, 83% of QK energy in the position subspace, sharp shift-like eigenstructure, V and OV read token identity, and the layer-0 MLP reads its output.
L0H3: local – rank-1 positive position-scalar QK (2.09, top singular value 2.87), a recency bias.
L0H4: broad – token-to-token QK but weak (top 0.71), so nearly uniform.
L0H5: broad – QK top 0.61, rank-4 OV with top singular value 8.3.
L1H0: broad – no direct position reading, K aligned with the running-mean heads (9.4×), QK top 4.8.
L1H1: broad – same structure, QK top 7.0, K from the broad heads at 9.8×.
L1H2: broad – same structure, QK top 8.0, K from the broad heads at 10.2×.
L1H3: broad – same structure, QK top 7.4, K from the broad heads at 9.9×.
L1H4: broad – same structure, QK top 7.6, K from the broad heads at 10.3×.
L1H5: broad – same structure, QK top 7.2, K from the broad heads at 10.2×.
L2H0: broad – high-rank content QK (effective rank 46), K from the broad heads at 5.7×.
L2H1: unclear – high-rank, sign-balanced QK, weakest K composition (4.3×).
L2H2: broad – high-rank QK (effective rank 48), K from the broad heads at 5.8×.
L2H3: broad – high-rank QK (effective rank 51), K from the broad heads at 6.2×.
L2H4: broad – high-rank QK (effective rank 49), K from the broad heads at 6.0×.
L2H5: broad – high-rank QK (effective rank 49), K from the broad heads at 5.8×.
L3H0: copy – positive-definite-like QK (eigenvalue sums 30.8 against −3.5, trace/nuclear norm 0.20), matches similar earlier states.
L3H1: copy – the strongest matching head (52 against −1.6, trace/nuclear norm 0.44), K slightly composed with L0H2 (1.6×).
L3H2: broad – K reads the broad heads at 4.2×, Q reads L2H2 at 1.7×, no matching sign.
L3H3: broad – K from the broad heads at 4.7×, Q reads L2H2 at 1.6×.
L3H4: broad – K from the broad heads at 3.4×, Q reads L2H2 at 1.5×.
L3H5: broad – lowest QK (top 2.1, norms 7.2/6.9), very large OV (top 16.9), a context-averaging head.

Reasoning:
- **Order.** A sharp, high-frequency positional previous-character head in layer 0, with the layer-0 MLP consuming its output, only makes sense if character order carries information. Within-line shuffling would remove any benefit of such a head, so I judge the text was used as is.
- **Corpus.** Evidence on the corpus is weak.
  - Four of six layer-0 heads are near-uniform bag-of-context averagers, and two late heads (L3H0, L3H1) are strong content-matching heads. That fits text with strong in-context vocabulary repetition, which favours Python.
  - Against Python, there is no strong prev-token K-composition (the classic induction circuit), which a Python-trained model would normally show. That pushes some weight to English or romaji.
  - I could not separate English from romaji, because that needs the token embeddings and output layer, which are not available.

corpus: python
order: as is
probabilities: python=0.38 romaji=0.28 english=0.34; as is=0.88 shuffled=0.12
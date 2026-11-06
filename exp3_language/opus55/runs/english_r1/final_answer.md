**Observations**

- **Layer 0 reads mostly a small block of dimensions.**
  - `ln1_w.0` is strongly bimodal: about 100 dimensions are ≥0.3 (top values 1.03, 0.98, 0.98…). The other 283 have a median of 0.107, and 52 are below 0.05.
  - These high-weight dimensions are almost exactly the 24-dimensional subspace read by the queries and keys of head L0H2 (correlation 0.895).
- **Four layer-0 heads have untrained query/key weights.** L0H0, H1, H4 and H5:
  - Raw query rows have norms 3.31, 3.09, 3.97 and 3.19, against 3.14 expected at initialization. With LayerNorm folded in, their query-key products have norms of only 0.2–0.9, so they attend uniformly over the prefix.
  - Their value-output products are trained but have rank about 3 (singular values 22.5, 13.9, 5.9, then 1.5). They read the top rotation plane of L0H2's positional subspace and write into a few very large dimensions (222, 78, 360, 72).
  - Every layer-1 key reads that output: key composition is 40–63 times the random level, and 72–78% of each L1 key matrix lies in this 3-dimensional subspace. The query bias times the key (10–20) points into the same place.
  - This is a start-of-window / attention-sink signal, not a bag of characters.
- **L0H2 is the only real positional head.**
  - Its raw query and key norms are 30.8 and 28.3, about 10 times initialization. 95% of its query-key product lies inside the 24-dimensional positional subspace.
  - The eigenvalues come in rotation pairs: 8.5@±53°, 7.9@±104°, 7.7@±69°, 6.9@±157°, 6.3@±32°, and a negative real −6.7. This is the shift-operator signature of a fixed-offset head.
  - Its values read non-positional (character) directions. The value-output spectrum is flat over about 20 dimensions (4.0, 3.85, 3.74 … 2.43), so it carries character identity.
  - Its output is read by L1 values (4.2–8.2 times random), L1 queries (3–4.5 times) and the layer-0 MLP.
- **No later head uses position directly.**
  - The share of each L1–L3 query-key product inside the positional subspace is 0.05–0.13, close to the random level of 0.05.
  - Their positional components are 0.1–0.2, versus 8.6 for L0H2.
  - The layer-0 MLP neurons do not read the positional subspace either (largest share 0.07, against 0.06 random).
- **L3H1 matches tokens across positions.**
  - Its query-key product is positive-definite: positive/negative eigenvalue ratio 2.81 (5.9 inside the layer-0 input subspace), with a flat spectrum.
  - On the key side, its match through L0H2's output is +0.84 to +0.90, spread over about 12 positive eigenvalues. It is also positive through L1 heads (+0.47 to +0.73) and L2H1 (+0.71).
  - Key composition from L0H2 is 2.36 times random; for every other later head it is about 1. Its value-output norm is large (40.9).
- **L3H5 is near-uniform.** Its query-key norm is 6.7 with tiny biases, and it has the largest value-output norm of any head (45.4).

**Heads**

- L0H0: broad. Query-key product at initialization level (0.4), so uniform attention; output is a rank-2 start-of-window signal.
- L0H1: broad. Same as L0H0 (query-key norm 0.2).
- L0H2: previous. Strongly trained shift-operator query-key product in the positional subspace; values carry character identity, used downstream.
- L0H3: unclear. Rank-1 positive query-key product (2.1@0°) along the start-of-window direction; small output (1.77).
- L0H4: broad. Uniform attention (query-key norm 0.9); feeds the sink signal.
- L0H5: broad. Uniform attention (query-key norm 0.6); feeds the sink signal.
- L1H0: broad. Keys are dominated by the sink signal; content-based with no recency; queries and values read L0H2's output.
- L1H1: broad. Same pattern as L1H0.
- L1H2: unclear. Same, plus weak matching of "previous character = key character" (+0.25).
- L1H3: unclear. Same, matching +0.42; value composition with L0H2 is the largest (8.2).
- L1H4: broad. Sink signal plus content; no positional component.
- L1H5: broad. Same as L1H4.
- L2H0–L2H5: broad. All six look alike: high-rank content query-key products, keys about 43% in the sink signal, no positional component.
- L3H0: unclear. Partly similarity-based (positive/negative ratio 1.53), with some sink use.
- L3H1: copy. Positive-definite token matching, with keys matched against the shifted characters carried by L0H2 and L1. This is the induction signature.
- L3H2: broad. Content plus sink.
- L3H3: broad. Content plus sink.
- L3H4: broad. Content plus sink.
- L3H5: broad. Nearly flat attention and a very large output.

**Reasoning**

- **Order: as is.**
  - Shuffling within lines would make the character at a fixed offset worthless. Then a sharp, heavily trained previous-character head that transports about 20 dimensions of character identity would make no sense.
  - So would a head that matches the current character against the shifted previous characters (L3H1).
  - In shuffled text, the uniform layer-0 heads would be ideal for collecting the bag of characters. Here they carry only about 3 positional dimensions.
- **Corpus: python is unlikely.**
  - Python indentation (runs of leading spaces) and its heavy identifier repetition need counting and relative-position heads, plus strong, early induction.
  - This network has no positional machinery beyond one previous-character head, and only one moderate copy head, in the last layer.
- **Romaji vs english: weakly romaji.**
  - The model spends almost no capacity on offsets beyond one character: four idle sink heads, and content-only attention afterwards. That fits romaji's very regular consonant-vowel syllable structure, where the current and previous character fix the syllable state.
  - English spelling benefits more from multi-offset local heads. Still, english stays close.
- **Caveat:** without the embeddings, the corpus judgement rests on inference, so it is weak.

corpus: romaji
order: as is
probabilities: python=0.17 romaji=0.45 english=0.38; as is=0.85 shuffled=0.15
**Observations**

- **L0H4 has a nearly flat QK form.** Its top singular value is 0.319, against 3.7 to 20 for the other heads. Its attention is close to uniform over the prefix. Its OV matrix is concentrated, with singular values 18.8, 15.4, 5.6 and effective rank 12.2, so it carries a low-dimensional summary of the prefix, most plausibly a character-count feature. Its key-side composition into every layer-1 head is large (0.47 to 0.51, against a random baseline of 0.051), and into layers 2 and 3 it is still 0.09 to 0.26.
- **L0H5 has the most asymmetric QK.** Its symmetric fraction is 0.62, while the other heads are 0.70 to 0.77 (about 0.71 is random). Its QK is sharp (top singular values 14.1, 13.8, 13.2). It also has the strongest value composition in the network into layer 1 (L0H5→L1H3 0.146, L0H5→L1H1 0.130).
- **Layer-1 queries and keys are sharp.** L1H5 has QK singular value 20.2 and L1H1 has 19.1. L1H5's queries read L0H5's output more than any other head's (0.093).
- **No prev-token → key path.** Composition of L0H5 into layer-1 keys is at baseline (about 0.05 to 0.08). The only strong key-side sources are L0H4 and L0H0. Query composition is weak everywhere (at most 0.095).
- **Layers 2 and 3 are diffuse.** Their QK bilinear forms have effective rank 50 to 61 and singular values of 4 to 11, which suggests spread-out content matching rather than a sharp pattern.
- **Interpretation.** Strong verbatim copying would normally produce an induction path from a previous-token head into layer-1 keys. There is none, which argues against python and as-is English, both of which repeat identifiers or names heavily. A sharp, asymmetric L0H5 argues against a purely shuffled model, since shuffling removes any use for a previous-character head. Without embeddings or positional embeddings these readings are indirect.

**Heads**

- L0H0: unclear. Symmetric QK (0.76), moderate sharpness (5.2). Strong key input into all layer-1 heads (0.27 to 0.40). Probably a letter-identity or same-letter feature.
- L0H1: local. Sharp QK (17.2), but symmetric (0.76), so it is similarity-based rather than clearly shifted. Weak evidence.
- L0H2: unclear. Moderate QK (4.5), no clear signature. Its highest query composition is into L1H0 (0.095), which is weak.
- L0H3: unclear. QK 7.7, effective rank 25. Key input into layer 1 is 0.12 to 0.16.
- L0H4: broad. Flat QK (top singular value 0.32) with a concentrated OV (18.8, 15.4, effective rank 12). It averages a low-dimensional feature over the prefix and is read by keys across all later layers.
- L0H5: previous. Most asymmetric QK (symmetric fraction 0.62), sharp (14.1). Its value output is the strongest composition source into layer 1. It does not feed layer-1 keys, so it is not an induction feeder.
- L1H0: unclear. QK 8.9. Keys read L0H4 (0.34).
- L1H1: unclear. Sharp QK (19.1). Keys read L0H4 (0.50), and queries do not.
- L1H2: unclear. QK 14.5. Keys read L0H4 (0.48).
- L1H3: unclear. QK 16.0. Keys read L0H4 (0.51).
- L1H4: unclear. QK 14.8. Keys read L0H4 (0.49).
- L1H5: local. Sharpest QK (20.2). Its queries read L0H5's output (0.093), so it probably uses the previous-character signal. Weak evidence.
- L2H0: broad. Diffuse QK (7.5, effective rank 56.5). Key input from L0H4 is 0.18.
- L2H1: unclear. QK 7.3, effective rank 57. Only weak composition.
- L2H2: unclear. QK 10.8, effective rank 51. Key input from L0H4 is 0.26.
- L2H3: unclear. QK 8.1. Key input from L0H4 is 0.26.
- L2H4: unclear. QK 11.6. Key input from L0H4 is 0.24.
- L2H5: unclear. QK 6.3. Weak composition.
- L3H0: unclear. QK 5.6, diffuse. Weak composition.
- L3H1: unclear. QK 4.4, diffuse.
- L3H2: unclear. QK 6.2. Key input from L0H4 is 0.13.
- L3H3: unclear. QK 3.7, the weakest in the network.
- L3H4: unclear. QK 5.7. Key input from L0H4 is 0.11.
- L3H5: unclear. QK 5.4. Highest OV singular value in layer 3 (13.0), but no clear role.

**Reasoning**

The strongest structural signals are the bag-of-characters head L0H4 and a sharp, asymmetric previous-character head L0H5. Romanized Japanese is vowel-heavy and follows consonant-vowel alternation, so a previous-character head and a document-level letter-ratio feature are both highly useful. Its literature has little verbatim repetition, so the absence of an induction path fits. English as-is would likely form induction-like copying for names and repeated words, and python would form strong copying and indentation tracking, so both fit less well. Shuffled text would not need a sharp asymmetric previous-character head, so it is the main alternative, which is why its probability is not negligible. This is a judgement from indirect weight evidence, with low confidence overall.

corpus: romaji
order: as is
probabilities: python=0.15 romaji=0.50 english=0.35; as is=0.70 shuffled=0.30
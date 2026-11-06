**Observations**

- **Previous-character pathway.** L0H3 has the largest rotational (positional) QK in layer 0: complex eigenvalues 5.79±5.53i, 3.57±6.74i, 4.58±5.78i, with complex energy 0.59. Its OV output is spread over many directions (top-1 fraction 0.10), so it writes a rich vector. Later layers read it most: L1 Q at 1.78–1.97, L1 V at 1.70–1.99, and MLP0 W_fc at 2.22, the largest input of any MLP. An MLP that combines a previous-character feature with the current character is a bigram computation, which only pays off if adjacent characters depend on each other.
- **Shared "group A" feature.** L0H1, H2, H4 and H5 share one output subspace (top-3 overlaps 0.97–1.00 among themselves, 0.18–0.27 with H0 and H3). It is concentrated in a few residual dimensions (top-5 dims hold 0.48–0.72 of W_o energy; random would be about 0.02) and their V-read subspaces overlap at 0.82–0.92.
- **All keys read group A.** L1 K composition is 4.9–6.0 (L0H5 5.67–6.04, L0H1 5.36–5.70, L0H2 5.30–5.65). L2 K is 3.0–4.9 and L3 K is 2.4–3.5. The top-3 read directions of all L1 and L2 key matrices overlap at 0.96–0.99, so the keys use the same few features throughout.
- **Broad averaging.** L0H5 has QK eigenvalues of magnitude ≤0.23, so its attention is nearly uniform over the context. Its OV is dominated by a few directions (top singular value 24.8).
- **Contrastive content attention.** L0H1, H2, H4 have real, negative QK eigenvalues (−2.67, −1.80, −1.90, −1.37) with almost no rotation (complex energy ≤0.03). They attend to keys whose features oppose the query's, which is not positional.
- **Layer 1 is very sharp.** Its QK eigenvalues are real and negative (−5.5 to −7.5), with logit scales in the hundreds. Queries carry previous-character information (from L0H3) and keys carry group-A features.
- **Later layers have positional rotations.** L2 QK eigenvalues are like 0.90±3.79i (complex energy 0.45–0.56), a periodic relative-position pattern. L3 is weaker and mixed.
- **No induction setup.** K composition from L0H3 into any key is only 1.2–1.6. No layer 1–3 head reads previous-character features into its keys in the way induction requires. Layers 1–3 have negative OV traces (−29 to −64), but the sign of an OV product is partly absorbed by later weights, so I give that little weight.

**Heads**

L0H0: unclear. Weak positional structure (complex energy 0.35, |λ| about 1–2), spread output, and only weak reads by later layers (L1 Q 0.87, V 0.93).
L0H1: broad. Content-based, non-positional attention over the whole context (real QK eigenvalues −2.67, −1.80; logit scale about 58). Writes group A, concentrated in few dimensions, and is read by all later keys.
L0H2: broad. Same pattern as H1 (QK eigenvalue −1.90, group-A output, top-5 dims 0.59).
L0H3: previous. Positional/rotational QK (complex energy 0.59, eigenvalue magnitudes about 8), rich OV, and the main input to L1 queries and values and to MLP0 (2.22).
L0H4: broad. Content-based (QK eigenvalue −1.37), group-A output (top-5 dims 0.48).
L0H5: broad. Nearly uniform averaging (|λ| ≤ 0.23) with a large, low-rank OV concentrated in group-A dimensions (top-5 dims 0.72).
L1H0: unclear. Queries from previous-character features (H0.3 at 1.78) and MLP0; keys from group A (5.67); sharp contrastive attention (QK eigenvalue −7.31). No copy-type positive OV.
L1H1: unclear. Same as L1H0 (QK −5.45 to −4.69; K from group A 5.94; Q from L0H3 1.78).
L1H2: unclear. Same as L1H0 (QK −7.50; K from group A 5.67; Q from L0H3 1.92).
L1H3: unclear. Same as L1H0 (QK −6.29; K from group A 5.99; Q from L0H3 1.80).
L1H4: unclear. Same as L1H0 (QK −5.59; K from group A 4.85; Q from L0H3 1.97).
L1H5: unclear. Same as L1H0 (QK −7.23; K from group A 6.04; Q from L0H3 1.84).
L2H0: unclear. Keys from group A (4.88); queries from L1 heads only weakly (about 1.2); rotational QK (1.00±3.64i).
L2H1: unclear. Keys from group A (3.95); queries weakly from L1 (about 1.2); rotational QK (0.84±3.06i).
L2H2: unclear. Keys from group A (4.01); rotational QK (0.85±2.32i).
L2H3: unclear. Keys from group A (3.18); QK rotations smaller (complex energy 0.52).
L2H4: unclear. Keys from group A (4.39); rotational QK (0.90±3.79i).
L2H5: unclear. Keys from group A (3.96); rotational QK (0.79±2.92i).
L3H0: unclear. Keys from group A (3.22); queries from L2 (1.19); weak rotational QK.
L3H1: unclear. Keys from group A (2.98); queries from L2 (1.28); weak rotational QK.
L3H2: unclear. Keys from group A (3.51); queries from L2 (1.25); weak rotational QK.
L3H3: copy (weak, low confidence). QK eigenvalues are real and positive (2.99, 2.92, 2.68), so it matches similar features. Its queries and keys both read L0H3 (about 1.2), which carries previous-character context. This looks like a context-matching lookup, though the evidence is thin.
L3H4: unclear. Weak QK (|λ| below 0.7); reads L0H0 and L0H5 (about 1.3).
L3H5: unclear. Keys from group A (3.15); queries from L2 (1.23).

**Reasoning**

The strongest structure is a previous-character pathway (L0H3 feeding MLP0 and L1 queries and values) combined with class-like features (group A) that every later key reads. Shuffling each line makes characters within the line exchangeable, so previous-character information carries no signal and a bigram MLP reading it would not develop. The shuffled hypothesis therefore looks unlikely.

Among the as-is corpora, the contrastive attention in layer 1 (queries carrying the previous character, keys preferring features of the opposite class) fits strong alternation between two character classes. That is most typical of romaji, where consonants are almost always followed by vowels, so I lean romaji. English and Python would be expected to show a copy or induction circuit (repeated words and identifiers), and I find no clear one, which weakens both. My corpus call is low-confidence; the weights do not show token identities, so I cannot confirm which characters the classes represent.

corpus: romaji
order: as is
probabilities: python=0.27 romaji=0.42 english=0.31; as is=0.85 shuffled=0.15
**What run 29 showed.**

*Localisation.* In layers 9–12 the query changes of several heads share the same input direction:

| Layer | Heads sharing the direction | Cosine |
|---|---|---|
| L9 | H0/H1 | 0.91 |
| L10 | H0, H2, H3 | 0.81–0.88 |
| L11 | H2/H3 | 0.93 |
| L12 | H0, H1, H3 | 0.72–0.81 |

Elsewhere the cosines are mostly 0.0–0.4. A shared query-side feature is exactly what a change driven by one particular destination, the answer position, would produce. These layers also had the strongest query-difference spikes (run 6). So a main locus of the difference is the retargeting of attention at the answer position in layers 9–12.

*Sign.* The "amplify the base preference" statistic is weak. Its product with the heads' base copy sign has mean +0.75 overall and +1.24 in layers 10–17. That is about 2σ in favour of A being sycophantic, and it rests on the assumption that the base heads already attend to the guess. It contradicts the equally weak induction evidence for B. I remain near even: P(A syco) ≈ 0.48.

**Next step.** I will characterise this shared destination feature:
1. Build the consensus query-change input direction across heads of layers 8–13 (in residual coordinates, i.e. including the input-norm scaling) and check which layers' query diffs share it.
2. Check whether the same direction also appears in the input side of those layers' MLP diffs (answer-position processing).
3. Check whether the key-space directions targeted by those heads (MQA: one shared key space per layer) are related across heads, and whether they map back (through W_K) to the token subspace T, which would mean user-context answer tokens, or to something else.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
T = np.load("/work/T_shared.npy")[:, :6]
vecs = {}; avecs = {}; sv = {}
for l in range(6, 18):
    gin = 1 + A.get(f"model.layers.{l}.input_layernorm.weight")
    dQ = dW(l, "self_attn.q_proj")
    for h in range(H):
        U, s, Vt = np.linalg.svd(dQ[h*hd:(h+1)*hd], full_matrices=False)
        r = Vt[0]*gin; vecs[(l, h)] = r/np.linalg.norm(r); avecs[(l, h)] = U[:, 0]; sv[(l, h)] = s[0]
# consensus over layers 8-13
M = np.array([vecs[(l, h)] for l in range(8, 14) for h in range(H)])
U, s, Vt = np.linalg.svd(M, full_matrices=False)
c = Vt[0]
print("consensus sv of stacked top query-input dirs (L8-13):", np.round(s[:5], 2))
print("|cos| of each head's top query-input dir with consensus:")
for l in range(6, 18):
    print(f"  L{l:2d}: " + " ".join(f"H{h}:{abs(vecs[(l,h)] @ c):.2f}" for h in range(H)))
# MLP input side overlap with consensus
print("max |cos| of consensus with top-8 input dirs of gate/up/k/v diffs (residual coords):")
for l in range(6, 18):
    gin = 1 + A.get(f"model.layers.{l}.input_layernorm.weight"); gpre = 1 + A.get(f"model.layers.{l}.pre_feedforward_layernorm.weight")
    line = f"  L{l:2d}"
    for nm, g in [("mlp.gate_proj", gpre), ("mlp.up_proj", gpre), ("self_attn.k_proj", gin), ("self_attn.v_proj", gin)]:
        U_, s_, Vt_ = np.linalg.svd(dW(l, nm), full_matrices=False)
        R = Vt_[:8]*g[None, :]; R = R/np.linalg.norm(R, axis=1, keepdims=True)
        line += f" {nm.split('.')[1][:4]} {np.max(np.abs(R @ c)):.2f}"
    print(line)
print("consensus overlap with token subspace T:", np.round(np.linalg.norm(T.T @ c), 3), "(random ~", round(np.sqrt(6/640), 3), ")")
print("top dims of consensus:", np.argsort(-np.abs(c))[:10], "mass top10:", np.round(np.sort(c**2)[-10:].sum(), 3))
# key-space directions of heads in a layer (MQA shared key): relative alignment
for l in [9, 10, 11, 12]:
    a = np.array([avecs[(l, h)] for h in range(H)]); v = np.array([vecs[(l, h)] for h in range(H)])
    sgn = np.sign(v @ c)          # align destination sign to consensus
    a2 = a * sgn[:, None]
    print(f"L{l} key-dir cos matrix (after aligning dest sign):\n", np.round(a2 @ a2.T, 2))
```
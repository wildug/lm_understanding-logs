Run 24 used denoised profiles (top 6 joint components per layer), and the self-attention sign pattern did **not** generalise. Across all layers, copy heads split 17 positive / 19 negative and suppressors 8 / 4. Only about half the profiles peak at Δ ≤ 2. The clean "copy heads less self / suppressor more self in A" lever is specific to L15 (h0, h1, h3) and L9 (h0 copy −1.00), with some support in L7 (h1 +, h3 −) and L12. It is not a network-wide rule.

**Where the evidence stands.** All my direction evidence now comes from attention-pattern (QK) changes whose meaning depends on what the affected key positions are:
- the L15/L9 self/near-position lever suggests A is sycophantic (A's copiers move attention away from the answer slot's own region toward the prompt, and its suppressor parks on itself);
- the weaker network-wide matching statistic and the late-layer S-copy hint (L17h1, L16) lean B.

Nothing is decisive. P(A sycophantic) ≈ 0.55.

**Next: the MLPs at the level of individual units**, which I have not examined directionally. A unit's *gain* is sign-anchored relative to the shared weights: the projection of its Δ onto its own gate row, up row and down column says whether A drives that unit's existing function more or less than B. I'll compute per-unit gains for gate, up and down. I'll compare them with a null formed by projecting each unit's Δ onto a different unit's weights, and list units with significant gains, especially those coherent across gate/up/down. Units with strongly significant gain changes in the late layers would be candidate carriers of the behaviour. Their read/write directions (e.g. reading the L15 lever's v, or writing the token subspace S) can then be interpreted.

```python
import numpy as np
rng = np.random.default_rng(8)
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L = 18
def p(l, n): return f"model.layers.{l}.{n}.weight"
allres = []
for l in range(L):
    g = {}
    for n, ax in [("mlp.gate_proj", 1), ("mlp.up_proj", 1), ("mlp.down_proj", 0)]:
        a, b = A[p(l, n)], B[p(l, n)]
        if ax == 0: a, b = a.T, b.T    # rows = units
        d = a - b; m = (a + b) / 2
        own = np.sum(d * m, 1) / np.sum(m * m, 1)
        perm = rng.permutation(m.shape[0])
        null = np.sum(d * m[perm], 1) / np.sqrt(np.sum(m * m, 1) * np.sum(m[perm] ** 2, 1))
        z = own / null.std()
        g[n.split(".")[1][:2]] = z
    zg, zu, zd = g["ga"], g["up"], g["do"]
    # combined: unit output scale ~ gelu(gate)*up*down ; coherent gain = sum of the three z's
    comb = zg + zu + zd
    top = np.argsort(-np.abs(comb))[:6]
    allres.append((l, comb))
    print(f"L{l:2d} sd(z): gate {zg.std():.2f} up {zu.std():.2f} down {zd.std():.2f} | corr(up,down) {np.corrcoef(zu, zd)[0,1]:+.2f} | max|comb| units {top} comb {np.round(comb[top],1)} (g/u/d {[(round(zg[i],1), round(zu[i],1), round(zd[i],1)) for i in top[:3]]})")
```
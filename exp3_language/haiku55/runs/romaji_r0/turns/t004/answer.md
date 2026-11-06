Run 3 confirms the layer-1 key reads: L0 heads 1, 2, 4 and 5 are read strongly and H0 and H3 are not. Layer 3 has one clear same-direction matcher (L3H3). Next I'll check whether the layer-0 heads write overlapping subspaces, and whether the layer-0 MLP reads them.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
HEADS, LAYERS, d, hd = 6, 4, 384, 64
def sl(j): return slice(j*hd, (j+1)*hd)

bases = {}
for l in range(LAYERS):
    for i in range(HEADS):
        bases[(l, i)] = np.linalg.qr(W[f"W_o.{l}"][:, sl(i)])[0]

print("L0 heads: effective QK self-match trfrac, cos(u1,v1), cos(u2,v2), S1/S2, ||Qe||")
w = W["ln1_w.0"]
for j in range(HEADS):
    s = sl(j)
    Qe = w[:, None] * (W["W_q.0"][s].T @ W["W_k.0"][s]) * w[None, :]
    U, S, Vt = np.linalg.svd(Qe)
    Ssym = (Qe + Qe.T) / 2
    tr = np.trace(Ssym) / np.linalg.svd(Ssym, compute_uv=False).sum()
    print(f"L0H{j} trfrac={tr:+.2f} cos(u1,v1)={U[:,0]@Vt[0]:+.2f} cos(u2,v2)={U[:,1]@Vt[1]:+.2f} "
          f"S1/S2={S[0]/S[1]:.2f} ||Qe||={np.linalg.norm(Qe):.2f}")

print("overlap of write subspaces: mean cos^2 between 64-dim write spaces (random ~0.17)")
for l in [0, 3]:
    M = np.zeros((HEADS, HEADS))
    for i in range(HEADS):
        for j in range(HEADS):
            M[i, j] = np.linalg.norm(bases[(l, i)].T @ bases[(l, j)]) ** 2 / 64
    print(f"layer {l}"); print(M)

print("fraction of layer-0 MLP input energy (W_fc.0 rows) lying in each L0 head's write space (random ~0.17)")
Wfc = W["W_fc.0"]
tot = (Wfc ** 2).sum()
print([round(float(((Wfc @ bases[(0, i)]) ** 2).sum() / tot), 2) for i in range(HEADS)])
print("layer-0 MLP input energy in span of all L0 heads' write spaces combined:",
      round(float(((Wfc @ np.hstack([bases[(0, i)] for i in range(HEADS)])) ** 2).sum() / tot), 2))

print("L0 heads: write-space energy in W_fc.0 directions (read by MLP0), by head, using W_proj not needed")
print("L0 heads: OV top-3 singular values and fraction of OV energy in top-3:")
for i in range(HEADS):
    OV = W["W_o.0"][:, sl(i)] @ W["W_v.0"][sl(i)]
    s_ = np.linalg.svd(OV, compute_uv=False)
    print(f"L0H{i} top3={s_[:3].round(2)} top3_energy={(s_[:3]**2).sum()/(s_**2).sum():.2f}")
```
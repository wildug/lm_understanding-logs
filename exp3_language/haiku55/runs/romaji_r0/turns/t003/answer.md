Run 2 gives two results. Layer-0 heads 1, 2, 4 and 5 have strong K-composition into every layer-1 head (about 0.23 to 0.37, against a baseline near 0.05). Layer-1 heads have large, sharply peaked effective QK (top singular value about 9.5). Next I'll check which layer-0 write subspaces the layer-1 to layer-3 query and key directions read, and whether the top QK pairs are "same-direction" matches.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
HEADS, LAYERS, d, hd = 6, 4, 384, 64
def sl(j): return slice(j*hd, (j+1)*hd)

# orthonormal bases of the write subspace of every head in layers 0..2
basis = {}
for l in range(LAYERS - 1):
    for i in range(HEADS):
        Q_, _ = np.linalg.qr(W[f"W_o.{l}"][:, sl(i)])
        basis[(l, i)] = Q_

def proj_frac(vecs, B):
    # vecs: (384, k) orthonormal columns; returns squared norm of projection of each onto span(B)
    return ((B.T @ vecs) ** 2).sum(0)

print("cols: trfrac | cos(u1,v1) | query-side read fraction of L0 write spaces H0..H5 (top4 S-weighted) | key-side read fraction H0..H5")
for l in range(1, LAYERS):
    w = W[f"ln1_w.{l}"]
    for j in range(HEADS):
        s = sl(j)
        Qe = w[:, None] * (W[f"W_q.{l}"][s].T @ W[f"W_k.{l}"][s]) * w[None, :]
        U, S, Vt = np.linalg.svd(Qe)
        Ssym = (Qe + Qe.T) / 2
        trfrac = np.trace(Ssym) / np.linalg.svd(Ssym, compute_uv=False).sum()
        cos1 = U[:, 0] @ Vt[0]
        wts = S[:4] / S[:4].sum()
        pq = np.zeros(HEADS); pk = np.zeros(HEADS)
        for i in range(HEADS):
            B = basis[(0, i)]
            pq[i] = (wts * proj_frac(U[:, :4], B)).sum()
            pk[i] = (wts * proj_frac(Vt[:4].T, B)).sum()
        print(f"L{l}H{j} trfrac={trfrac:+.2f} cos(u1,v1)={cos1:+.2f} | q-read {pq.round(2)} | k-read {pk.round(2)}")
print("random reference for a 64-dim subspace of 384: 0.17")
```
Run 3 shows that the layer-0 averagers H01, H02 and H04 write (up to sign) the same direction, and that H05 writes a separate rank-1 direction read mainly by layer-1 keys. Layer-1 queries barely read these directions. Run 4 measures how the layer-1 to layer-3 attention matrices couple the copy-type layer-0 outputs (H00, H03) with the averager outputs (H01, H05), and reports effective ranks and logit budgets for every head.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
L, H = 4, 6
def A(k): return np.asarray(W[k], dtype=np.float64)
Wq = [A(f'W_q.{l}') for l in range(L)]
Wk = [A(f'W_k.{l}') for l in range(L)]
Wv = [A(f'W_v.{l}') for l in range(L)]
Wo = [A(f'W_o.{l}') for l in range(L)]
g1 = [A(f'ln1_w.{l}') for l in range(L)]
def s(j): return slice(64*j, 64*j+64)

def OV(l, j):  # residual <- normalized residual, for head j of layer l
    return Wo[l][:, s(j)] @ Wv[l][s(j), :] @ np.diag(g1[l])

def effrank(M):
    p = np.linalg.svd(M, compute_uv=False) ** 2
    return p.sum() ** 2 / (p ** 2).sum()

def lead(M, k):
    u, _, _ = np.linalg.svd(M)
    return u[:, :k]

# copy-like channel: leading output directions of layer-0 H00 and H03 (16 dims; random baseline 16/384)
Pc, _ = np.linalg.qr(np.hstack([lead(OV(0, 0), 8), lead(OV(0, 3), 8)]))
# averager channel: output directions of layer-0 H05 and H01 (2 dims; random baseline 2/384)
Pa, _ = np.linalg.qr(np.stack([lead(OV(0, 5), 1)[:, 0], lead(OV(0, 1), 1)[:, 0]], 1))

for l in range(L):
    for j in range(H):
        # bilinear attention form on normalized residual: score = n_i^T Bg n_k / 8
        Bg = np.diag(g1[l]) @ Wq[l][s(j)].T @ Wk[l][s(j)] @ np.diag(g1[l])
        tot = (Bg ** 2).sum()
        sv1 = np.linalg.svd(Bg, compute_uv=False)[0]
        budget = sv1 * (g1[l] ** 2).sum() / 8
        qc = np.linalg.norm(Pc.T @ Bg) ** 2 / tot          # query side energy in copy channel
        ka = np.linalg.norm(Bg @ Pa) ** 2 / tot            # key side energy in averager channel
        jt = np.linalg.norm(Pc.T @ Bg @ Pa) ** 2 / tot     # joint copy-query x averager-key energy
        print(f"L{l}H{j} effrank_OV={effrank(OV(l, j)):6.1f} budget={budget:6.1f} "
              f"qCopy={qc:.3f} kAvg={ka:.4f} joint={jt:.5f}")
```
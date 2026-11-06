Run 3 gave the next step. The token-identity block of the QK forms is small everywhere, and the sign pattern of the OV writes is informative. I'll now check whether that token-identity block is symmetric (same-character matching, which needs no order) or asymmetric (directed character-pair matching, which needs order).

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
H, hd = 6, 64
def sl(j): return slice(j*hd, (j+1)*hd)
def ov(l, j):
    s = sl(j)
    return W[f"W_o.{l}"][:, s].astype(np.float64) @ W[f"W_v.{l}"][s, :].astype(np.float64)
def qk(l, j):
    s = sl(j)
    return W[f"W_q.{l}"][s].astype(np.float64).T @ W[f"W_k.{l}"][s].astype(np.float64)

A = np.concatenate([ov(0, 0), ov(0, 4)], axis=1)
U, S, _ = np.linalg.svd(A, full_matrices=False)
P = U[:, :32]

rng = np.random.default_rng(1)
rb = []
for _ in range(20):
    R = rng.standard_normal((32, 32)); rb.append(np.linalg.norm((R+R.T)/2)/np.linalg.norm(R))
print("random 32x32 symmetric-energy fraction ~", np.round(np.mean(rb), 3))

print("head  symfrac(B in P)  symfrac(full QK)  |B|F   eig(symB) max / min   antisym sv top3")
for l in range(4):
    for j in range(H):
        M = qk(l, j)
        B = P.T @ M @ P
        Bs = (B + B.T) / 2
        Ba = (B - B.T) / 2
        fs = np.linalg.norm(Bs) / np.linalg.norm(B)
        fm = np.linalg.norm((M + M.T) / 2) / np.linalg.norm(M)
        ev = np.linalg.eigvalsh(Bs)
        sa = np.linalg.svd(Ba, compute_uv=False)
        print(f"L{l}H{j}  {fs:.3f}  {fm:.3f}  {np.linalg.norm(B):7.3f}  {ev[-1]:+.3f} / {ev[0]:+.3f}   {sa[0]:.3f} {sa[1]:.3f} {sa[2]:.3f}")
```
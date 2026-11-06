The composition table shows that the layer-0 heads L0H0 and L0H4 write token-identity features that many layer-1 keys read, with K-composition around 0.3 against a random baseline of about 0.05. Next I'll test whether these token-identity directions are read on the query and key sides of the other heads.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H, hd = 6, 64
def sl(j): return slice(j*hd, (j+1)*hd)
heads = [(l, j) for l in range(4) for j in range(H)]
def ov(l, j):
    s = sl(j)
    return W[f"W_o.{l}"][:, s].astype(np.float64) @ W[f"W_v.{l}"][s, :].astype(np.float64)
def qk(l, j):
    s = sl(j)
    return W[f"W_q.{l}"][s].astype(np.float64).T @ W[f"W_k.{l}"][s].astype(np.float64)

# token-feature subspace: what the layer-0 near-identity heads (L0H0, L0H4) write
A = np.concatenate([ov(0, 0), ov(0, 4)], axis=1)
U, S, _ = np.linalg.svd(A, full_matrices=False)
print("sv of [OV L0H0 | OV L0H4] top10:", S[:10])
print("sv[30:40]:", S[30:40], " sv[60:70]:", S[60:70])
k = 32
P = U[:, :k]
for (l, j) in [(0, 0), (0, 4)]:
    C = P.T @ ov(l, j) @ P
    print(f"L{l}H{j}: trace(P'OV P)/|P'OV P|F = {np.trace(C)/np.linalg.norm(C):+.3f}, "
          f"frac of |OV|F^2 inside P = {np.linalg.norm(P.T@ov(l,j))**2/np.linalg.norm(ov(l,j))**2:.2f}")

# per-head: how much each head's query/key/value read of the residual lies in the token subspace
print("head  |Wq P|/|Wq|  |Wk P|/|Wk|  |Wv P|/|Wv|  |Wo' P|/|Wo'| (out side)  trB/|B|F (QK in P)  trC/|C|F (OV in P)  frac|QK|^2 in P  wtd-selfscore")
for (l, j) in heads:
    s = sl(j)
    Wq = W[f"W_q.{l}"][s].astype(np.float64)
    Wk = W[f"W_k.{l}"][s].astype(np.float64)
    Wv = W[f"W_v.{l}"][s].astype(np.float64)
    Wo = W[f"W_o.{l}"][:, s].astype(np.float64)
    fq = np.linalg.norm(Wq @ P) / np.linalg.norm(Wq)
    fk = np.linalg.norm(Wk @ P) / np.linalg.norm(Wk)
    fv = np.linalg.norm(Wv @ P) / np.linalg.norm(Wv)
    fo = np.linalg.norm(P.T @ Wo) / np.linalg.norm(Wo)
    M = qk(l, j)
    B = P.T @ M @ P
    C = P.T @ ov(l, j) @ P
    g2 = W[f"ln1_w.{l}"].astype(np.float64) ** 2
    tw = np.sum(g2 * np.diag(M)) / np.sum(g2)
    print(f"L{l}H{j}  {fq:.2f}  {fk:.2f}  {fv:.2f}  {fo:.2f}  "
          f"{np.trace(B)/np.linalg.norm(B):+.3f}  {np.trace(C)/np.linalg.norm(C):+.3f}  "
          f"{np.linalg.norm(B)**2/np.linalg.norm(M)**2:.3f}  {tw:+.4f}")
```
The composition results show that layer-0 heads L0H0 and L0H4 feed the keys of most later heads. Before classifying the sharp layer-0 heads, I want to check whether the asymmetric QK forms of L0H1 and L0H5 are structurally similar to each other, and whether the OV outputs of L0H0 and L0H4 point in the same direction.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=160)
hd = 64
def qk_ov(l, j):
    w1 = W[f"ln1_w.{l}"]; s = slice(j * hd, (j + 1) * hd)
    q = W[f"W_q.{l}"][s] * w1[None, :]
    k = W[f"W_k.{l}"][s] * w1[None, :]
    v = W[f"W_v.{l}"][s] * w1[None, :]
    o = W[f"W_o.{l}"][:, s]
    return q.T @ k, o @ v

heads = [(0, j) for j in range(6)] + [(1, j) for j in range(6)]
Ms, OVs = {}, {}
for h in heads:
    Ms[h], OVs[h] = qk_ov(*h)

print("head antisym_energy_frac  top sym eigs  bottom sym eigs")
for h in heads:
    M = Ms[h]
    A = (M - M.T) / 2; S = (M + M.T) / 2
    eS = np.linalg.eigvalsh(S)
    print(h, f"{np.linalg.norm(A)**2 / np.linalg.norm(M)**2:.2f}", eS[-3:].round(2), eS[:3].round(2))

print("cosine between QK bilinear forms, L0 heads")
C = np.array([[np.sum(Ms[a] * Ms[b]) / np.linalg.norm(Ms[a]) / np.linalg.norm(Ms[b]) for b in heads[:6]] for a in heads[:6]])
print(C)

print("cosine between top-3 output directions (left sing. vecs) of OV, L0 heads")
U = {}
for h in heads[:6]:
    u, s, _ = np.linalg.svd(OVs[h], full_matrices=False)
    U[h] = u[:, :3]
for a in heads[:6]:
    print(a, [round(float(np.linalg.norm(U[a].T @ U[b], 2)), 2) for b in heads[:6]])
```
Run 3 shows that L0H1 and L0H5 are the asymmetric, sharp heads (antisymmetric energy 0.55 and 0.61, against about 0.5 for random forms), while L0H2, L0H0 and L0H3 are more symmetric. L0H0, L0H3 and L0H4 write into the same output subspace (cosine 0.98 to 0.99). Before I classify the deeper layers, I'll check their asymmetry and how much their outputs overlap with that shared layer-0 subspace.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=160)
hd = 64
def parts(l, j):
    w1 = W[f"ln1_w.{l}"]; s = slice(j * hd, (j + 1) * hd)
    q = W[f"W_q.{l}"][s] * w1[None, :]
    k = W[f"W_k.{l}"][s] * w1[None, :]
    v = W[f"W_v.{l}"][s] * w1[None, :]
    o = W[f"W_o.{l}"][:, s]
    return q.T @ k, o @ v

_, ov_ref = parts(0, 4)
u_ref = np.linalg.svd(ov_ref, full_matrices=False)[0][:, :3]
print("head antisym_energy_frac  OV-top3 overlap with L0H4 subspace  |M|_2  |M|_F")
for l in range(4):
    for j in range(6):
        M, OV = parts(l, j)
        A = (M - M.T) / 2
        anti = np.linalg.norm(A) ** 2 / np.linalg.norm(M) ** 2
        u = np.linalg.svd(OV, full_matrices=False)[0][:, :3]
        ov_ov = np.linalg.norm(u_ref.T @ u, 2)
        sM = np.linalg.svd(M, compute_uv=False)
        print(f"L{l}H{j} {anti:.2f} {ov_ov:.2f} {sM[0]:7.3f} {np.linalg.norm(M):7.3f}")
```
Run 5 shows that the layer-0 queries and keys read the averager input subspace far above chance (about 0.17 to 0.47 of query or key energy, against 0.005 at random), while MLP0 ignores it (0.004). That subspace therefore looks positional, not token-based. Run 6 applies the same test to every head in layers 0 to 3: how much each head's query and key read the positional subspace, and whether that block of its bilinear form is symmetric (similarity or local) or asymmetric (shift or previous-token).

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

def OVparts(l, j):
    O = Wo[l][:, s(j)] @ Wv[l][s(j), :] @ np.diag(g1[l])
    u, sv, vt = np.linalg.svd(O)
    return u[:, 0], vt[0], sv[0]

# positional subspace = input directions read by the layer-0 averagers (H01, H05)
_, v05, _ = OVparts(0, 5)
_, v01, _ = OVparts(0, 1)
Vin, _ = np.linalg.qr(np.stack([v05, v01], 1))

print("random baseline energy for the 2-dim positional subspace: %.4f" % (2/384))
for l in range(L):
    for j in range(H):
        Rq = Wq[l][s(j)] @ np.diag(g1[l])
        Rk = Wk[l][s(j)] @ np.diag(g1[l])
        fq = np.linalg.norm(Rq @ Vin) ** 2 / np.linalg.norm(Rq) ** 2
        fk = np.linalg.norm(Rk @ Vin) ** 2 / np.linalg.norm(Rk) ** 2
        Bg = np.diag(g1[l]) @ Wq[l][s(j)].T @ Wk[l][s(j)] @ np.diag(g1[l])
        M = Vin.T @ Bg @ Vin
        sy = np.linalg.norm((M + M.T) / 2)
        asy = np.linalg.norm((M - M.T) / 2)
        print(f"L{l}H{j} qPos={fq:.4f} kPos={fk:.4f} sym={sy:.3f} asym={asy:.3f} "
              f"asym/sym={asy/(sy+1e-9):.2f} Bgfro={np.linalg.norm(Bg):.1f}")
```
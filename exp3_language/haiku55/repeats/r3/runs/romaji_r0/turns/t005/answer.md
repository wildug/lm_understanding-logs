Run 4 confirms that layer-1 attention is built from a query side that reads the copy channel and a key side that reads the two averager channels (about 40% of key energy versus a 0.5% random baseline). Run 5 checks whether those averager input directions are positional, by measuring how much the sharp layer-0 heads read them and whether their bilinear forms are asymmetric there.

```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
L, H, d = 4, 6, 384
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

# averager input directions (layer 0), in normalized-residual coordinates
_, v05, _ = OVparts(0, 5)
_, v01, _ = OVparts(0, 1)
Vin = np.stack([v05, v01], 1)
Vin, _ = np.linalg.qr(Vin)
print("random baseline for a 2-dim subspace: %.4f" % (2/384))

for l in [0]:
    for j in range(H):
        Rq = Wq[l][s(j)] @ np.diag(g1[l])
        Rk = Wk[l][s(j)] @ np.diag(g1[l])
        fq = np.linalg.norm(Rq @ Vin) ** 2 / np.linalg.norm(Rq) ** 2
        fk = np.linalg.norm(Rk @ Vin) ** 2 / np.linalg.norm(Rk) ** 2
        Bg = np.diag(g1[l]) @ Wq[l][s(j)].T @ Wk[l][s(j)] @ np.diag(g1[l])
        M = Vin.T @ Bg @ Vin
        sym = (M + M.T) / 2
        asym = (M - M.T) / 2
        print(f"L{l}H{j} query-energy-in-avg-input={fq:.4f} key={fk:.4f} | "
              f"2x2 sym-norm={np.linalg.norm(sym):.3f} asym-norm={np.linalg.norm(asym):.3f} "
              f"| Bg-total-fro={np.linalg.norm(Bg):.2f}")

# how strongly the averager input directions are read by all layer-0 heads' values and by MLP0
R_mlp0 = Wfc0 = A('W_fc.0') @ np.diag(A('ln2_w.0'))
print("MLP0 read energy in averager input dirs: %.4f" % (np.linalg.norm(R_mlp0 @ Vin) ** 2 / np.linalg.norm(R_mlp0) ** 2))

# do layer-0 query/key row spaces of the sharp heads (H00, H03) overlap the averager input subspace?
for j in [0, 3]:
    Rq = Wq[0][s(j)] @ np.diag(g1[0])
    Rk = Wk[0][s(j)] @ np.diag(g1[0])
    U_, S_, Vt_ = np.linalg.svd(np.vstack([Rq, Rk]), full_matrices=False)
    top = Vt_[:16]
    print(f"L0H{j} top-16 read-subspace energy in averager input dirs: "
          f"{np.linalg.norm(top @ Vin)**2 / 16:.4f}")
```
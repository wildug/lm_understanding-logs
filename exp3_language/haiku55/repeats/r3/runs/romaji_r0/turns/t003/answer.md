Run 2 shows that the layer-0 heads H05, H02, H01 and H04 are the main writers into layer-1 keys, and that layers 1–3 barely feed later attention. Run 3 checks what those four layer-0 heads write and read.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=180)
L, H, d = 4, 6, 384
def A(k): return np.asarray(W[k], dtype=np.float64)
Wq = [A(f'W_q.{l}') for l in range(L)]
Wk = [A(f'W_k.{l}') for l in range(L)]
Wv = [A(f'W_v.{l}') for l in range(L)]
Wo = [A(f'W_o.{l}') for l in range(L)]
g1 = [A(f'ln1_w.{l}') for l in range(L)]
g2 = [A(f'ln2_w.{l}') for l in range(L)]
Wfc = [A(f'W_fc.{l}') for l in range(L)]
def s(j): return slice(64*j, 64*j+64)

def pr(x):  # participation ratio of a vector's energy over coordinates
    x2 = x**2
    return (x2.sum())**2 / (x2**2).sum()

U, Vin, SV = {}, {}, {}
for j in range(H):
    O = Wo[0][:, s(j)] @ Wv[0][s(j), :] @ np.diag(g1[0])   # residual <- normalized residual, layer 0
    u, sv, vt = np.linalg.svd(O)
    U[j], Vin[j], SV[j] = u[:, 0], vt[0], sv[:3]

print("L0 OV singular values (top3):")
for j in range(H):
    print(f"  H0{j}: {SV[j].round(2)}  out-dir PR={pr(U[j]):.1f}  in-dir PR={pr(Vin[j]):.1f}")

print("cos between output directions:")
print(np.array([[U[i] @ U[j] for j in range(H)] for i in range(H)]))
print("cos between input directions:")
print(np.array([[Vin[i] @ Vin[j] for j in range(H)] for i in range(H)]))

# does MLP0 (reading after attention 0) read the averager input directions?
R_mlp0 = Wfc[0] @ np.diag(g2[0])
print("MLP0 read score of each head's input direction (1 = random):")
for j in range(H):
    print(f"  H0{j}: {np.sqrt(d) * np.linalg.norm(R_mlp0 @ Vin[j]) / np.linalg.norm(R_mlp0):.2f}")

# how strongly layer-1 keys/queries read each averager output direction (energy fraction)
print("layer-1 reading of averager output directions (energy fraction along u, 1/384 = random):")
for j1 in range(H):
    Rk = Wk[1][s(j1)] @ np.diag(g1[1])
    Rq = Wq[1][s(j1)] @ np.diag(g1[1])
    fk = [np.linalg.norm(Rk @ U[j]) ** 2 / np.linalg.norm(Rk) ** 2 for j in range(H)]
    fq = [np.linalg.norm(Rq @ U[j]) ** 2 / np.linalg.norm(Rq) ** 2 for j in range(H)]
    print(f"  L1H{j1} key  " + " ".join(f"{x:.3f}" for x in fk) + f" | query " + " ".join(f"{x:.3f}" for x in fq))

# per-head sharpness budget: top singular value * mean squared gain / 8, layer 0 and 1
for l in [0, 1]:
    budget = []
    for j in range(H):
        B = np.diag(g1[l]) @ Wq[l][s(j)].T @ Wk[l][s(j)] @ np.diag(g1[l])
        budget.append(np.linalg.svd(B, compute_uv=False)[0] * (g1[l] ** 2).sum() / 8)
    print(f"layer {l} logit-range budget per head:", np.round(budget, 1))
```
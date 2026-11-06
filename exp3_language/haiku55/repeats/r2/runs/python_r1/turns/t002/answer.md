The next run compares each head's QK form, OV form and norms, then measures cross-layer composition between heads.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H, hd = 6, 64
def sl(j): return slice(j*hd, (j+1)*hd)
heads = [(l, j) for l in range(4) for j in range(H)]
OV, QK, WQ, WK, WV = {}, {}, {}, {}, {}
for l, j in heads:
    s = sl(j)
    Wq = W[f"W_q.{l}"][s].astype(np.float64)
    Wk = W[f"W_k.{l}"][s].astype(np.float64)
    Wv = W[f"W_v.{l}"][s].astype(np.float64)
    Wo = W[f"W_o.{l}"][:, s].astype(np.float64)
    QK[(l, j)] = Wq.T @ Wk          # bilinear form resid_i^T QK resid_j
    OV[(l, j)] = Wo @ Wv            # residual -> residual value/output map
    WQ[(l, j)], WK[(l, j)], WV[(l, j)] = Wq, Wk, Wv

print("head |QK|F  symfrac  tr(QK)/384  |OV|F  trOV/|OV|F  posEigFrac  sumRe/sum|eig|  |Wq|F |Wk|F |Wv|F")
for l, j in heads:
    M = QK[(l, j)]; O = OV[(l, j)]
    Ms = (M + M.T) / 2
    ev = np.linalg.eigvals(O)
    print(f"L{l}H{j} {np.linalg.norm(M):7.3f} {np.linalg.norm(Ms)/np.linalg.norm(M):.2f} {np.trace(M)/384:+9.4f} "
          f"{np.linalg.norm(O):7.3f} {np.trace(O)/np.linalg.norm(O):+.3f} {np.mean(ev.real>0):.2f} "
          f"{np.sum(ev.real)/np.sum(np.abs(ev)):+.2f} {np.linalg.norm(WQ[(l,j)]):6.2f} {np.linalg.norm(WK[(l,j)]):6.2f} {np.linalg.norm(WV[(l,j)]):6.2f}")

def comp(A, B, kind):
    X = {'K': WK, 'Q': WQ, 'V': WV}[kind][B]
    O = OV[A]
    return np.linalg.norm(X @ O) / (np.linalg.norm(X) * np.linalg.norm(O))

rng = np.random.default_rng(0)
base = []
for _ in range(20):
    X = rng.standard_normal((64, 384))
    O = rng.standard_normal((384, 64)) @ rng.standard_normal((64, 384))
    base.append(np.linalg.norm(X @ O) / (np.linalg.norm(X) * np.linalg.norm(O)))
print("random baseline composition ~", np.round(np.mean(base), 3), np.round(np.std(base), 3))

for kind in ['K', 'Q', 'V']:
    print(f"--- {kind}-composition matrix (rows: source head A, cols: target head B in later layer)")
    print("      " + " ".join(f"L{l}H{j} " for l, j in heads))
    for A in heads:
        row = []
        for B in heads:
            if B[0] > A[0]:
                row.append(f"{comp(A, B, kind):.2f}")
            else:
                row.append("  . ")
        print(f"L{A[0]}H{A[1]} " + " ".join(f"{r:>4}" for r in row))
```
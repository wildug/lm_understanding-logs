The composition scores point to L0H4 as the main key input for every later layer, and L0H1 and L0H5 as the sharp rotational heads. Before I classify heads, I want the full head-by-head composition matrices and a typical logit-spread estimate, since the sharpness number so far is a maximum and overstates selectivity.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)

def hm(l, j):
    s = slice(64 * j, 64 * j + 64)
    return (W[f"W_q.{l}"][s].astype(np.float64), W[f"W_k.{l}"][s].astype(np.float64),
            W[f"W_v.{l}"][s].astype(np.float64), W[f"W_o.{l}"][:, s].astype(np.float64))

def comp(la, ja, lb, jb, kind):
    _, _, Wv_a, Wo_a = hm(la, ja)
    OV = Wo_a @ Wv_a
    Wq_b, Wk_b, Wv_b, _ = hm(lb, jb)
    R = {'q': Wq_b, 'k': Wk_b, 'v': Wv_b}[kind]
    wb = W[f"ln1_w.{lb}"].astype(np.float64)
    Reff = R * wb[None, :]
    return np.linalg.norm(Reff @ OV) / (np.linalg.norm(Reff) * np.linalg.norm(OV))

print("typical logit std per head (sqrt2*||diag(w)QK diag(w)||_F/8) and top-singular energy fraction of OV")
for l in range(4):
    w = W[f"ln1_w.{l}"].astype(np.float64)
    row = []
    for j in range(6):
        Wq, Wk, Wv, Wo = hm(l, j)
        QK = Wq.T @ Wk
        M = (w[:, None] * QK) * w[None, :]
        std = np.sqrt(2) * np.linalg.norm(M) / 8
        sv = np.linalg.svd(Wo @ Wv, compute_uv=False)
        row.append(f"H{j}:std={std:6.2f},ovtop={sv[0]**2 / np.sum(sv**2):.2f}")
    print(f"L{l} " + "  ".join(row))

for la, lb, kind in [(0, 1, 'k'), (0, 1, 'q'), (0, 1, 'v'), (1, 2, 'k'), (1, 2, 'q'), (2, 3, 'k'), (0, 2, 'k'), (0, 3, 'k')]:
    print(f"comp L{la}->L{lb} {kind}: rows = writer head j of L{la}, cols = reader head j of L{lb}")
    print(np.array([[comp(la, ja, lb, jb, kind) for jb in range(6)] for ja in range(6)]))
```
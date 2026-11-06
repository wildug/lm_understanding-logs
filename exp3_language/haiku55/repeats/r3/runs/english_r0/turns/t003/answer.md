```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=170)

def mats(l, j):
    s = slice(64*j, 64*j+64)
    Wq, Wk, Wv, Wo = W[f"W_q.{l}"], W[f"W_k.{l}"], W[f"W_v.{l}"], W[f"W_o.{l}"]
    g = W[f"ln1_w.{l}"]
    QK = (Wq[s] * g[None, :]).T @ (Wk[s] * g[None, :])
    OV = Wo[:, s] @ Wv[s]
    return QK, OV

M = {(l, j): mats(l, j) for l in range(4) for j in range(6)}
nrm = np.linalg.norm
keys = [(l, j) for l in range(4) for j in range(6)]

def kq(a, b):
    OVa = M[a][1]
    QKb = M[b][0]
    den = nrm(QKb) * nrm(OVa)
    return nrm(QKb @ OVa) / den, nrm(OVa.T @ QKb) / den

print("== L0H2 (sharpest layer-0 head) as source: K-comp, Q-comp into every later head ==")
for b in keys:
    if b[0] > 0:
        kc, qc = kq((0, 2), b)
        print(f"  -> L{b[0]}H{b[1]}: K={kc:.3f}  Q={qc:.3f}")

print()
print("== best earlier source for each later head (K-comp and Q-comp) ==")
for b in keys:
    if b[0] == 0:
        continue
    srcs = [a for a in keys if a[0] < b[0]]
    best_k = max(srcs, key=lambda a: kq(a, b)[0])
    best_q = max(srcs, key=lambda a: kq(a, b)[1])
    kk = kq(best_k, b)[0]
    qq = kq(best_q, b)[1]
    print(f"  L{b[0]}H{b[1]}: bestK from L{best_k[0]}H{best_k[1]} ({kk:.3f}) | bestQ from L{best_q[0]}H{best_q[1]} ({qq:.3f})")

print()
print("== strongest composition pairs with source in layer>=1 ==")
pairs = []
for a in keys:
    if a[0] == 0:
        continue
    for b in keys:
        if b[0] > a[0]:
            kc, qc = kq(a, b)
            pairs.append((kc, qc, f"L{a[0]}H{a[1]}->L{b[0]}H{b[1]}"))
for kc, qc, name in sorted(pairs, key=lambda t: -max(t[0], t[1]))[:12]:
    print(f"  {name:14s} K={kc:.3f} Q={qc:.3f}")
```
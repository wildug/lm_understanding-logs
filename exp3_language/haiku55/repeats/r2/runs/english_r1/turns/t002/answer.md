```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
H, L, HD, D = 6, 4, 64, 384
def f(a): return float(np.linalg.norm(a))
def smax(a): return float(np.linalg.norm(a, 2))

Qe, Ke, Oe = {}, {}, {}
print("== per head, LN gain applied: |Q| |K| smax(Q) smax(K) smax(QK) | |O| tr/|O| posEigFrac")
for l in range(L):
    g1 = W[f"ln1_w.{l}"].astype(float)
    Wq, Wk, Wv, Wo = [W[f"{n}.{l}"].astype(float) for n in ["W_q", "W_k", "W_v", "W_o"]]
    for j in range(H):
        s = slice(j * HD, (j + 1) * HD)
        Q = Wq[s] * g1[None, :]          # 64 x 384, reads LN(x) as x-space map
        K = Wk[s] * g1[None, :]
        V = Wv[s] * g1[None, :]
        O = Wo[:, s] @ V                 # 384 x 384, residual -> residual
        M = Q.T @ K                      # 384 x 384, QK bilinear form
        Qe[(l, j)], Ke[(l, j)], Oe[(l, j)] = Q, K, O
        ev = np.linalg.eigvals(O)
        posfrac = ev.real[ev.real > 0].sum() / np.abs(ev).sum()
        print(f"L{l}H{j} {f(Q):6.2f} {f(K):6.2f} {smax(Q):6.2f} {smax(K):6.2f} {smax(M):7.2f} | {f(O):6.2f} {np.trace(O)/f(O):7.3f} {posfrac:6.3f}")

print("== composition: earlier head a -> later head b (K-comp and Q-comp, x sqrt(384), ~1 for random)")
rows = []
keys = sorted(Qe.keys())
for a in keys:
    for b in keys:
        if b[0] <= a[0]:
            continue
        Oa = Oe[a]
        kc = f(Ke[b] @ Oa) / (f(Ke[b]) * f(Oa)) * np.sqrt(D)
        qc = f(Qe[b] @ Oa) / (f(Qe[b]) * f(Oa)) * np.sqrt(D)
        rows.append((kc, qc, a, b))
kcs = np.array([r[0] for r in rows]); qcs = np.array([r[1] for r in rows])
print(f"median Kcomp={np.median(kcs):.3f} p90={np.percentile(kcs,90):.3f} max={kcs.max():.3f} | median Qcomp={np.median(qcs):.3f} p90={np.percentile(qcs,90):.3f} max={qcs.max():.3f}")
print("top K-comp pairs (kc, qc, a, b):")
for r in sorted(rows, key=lambda r: -r[0])[:20]:
    print(f"  {r[0]:6.3f} {r[1]:6.3f}  L{r[2][0]}H{r[2][1]} -> L{r[3][0]}H{r[3][1]}")
print("top Q-comp pairs (kc, qc, a, b):")
for r in sorted(rows, key=lambda r: -r[1])[:20]:
    print(f"  {r[0]:6.3f} {r[1]:6.3f}  L{r[2][0]}H{r[2][1]} -> L{r[3][0]}H{r[3][1]}")
print("L0H2 outgoing composition (kc, qc to each later head):")
for r in rows:
    if r[2] == (0, 2):
        print(f"  -> L{r[3][0]}H{r[3][1]} Kcomp={r[0]:6.3f} Qcomp={r[1]:6.3f}")
```
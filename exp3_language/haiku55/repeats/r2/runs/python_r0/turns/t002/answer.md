Next I'll compute per-head statistics: the QK bilinear form and OV circuit for each head, using LayerNorm gains. I'll also measure composition scores between heads, which show which earlier heads write information that later heads read.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
hd = 64
heads = [(l, j) for l in range(4) for j in range(6)]
def sl(j): return slice(j * hd, (j + 1) * hd)

Qe, Ke, Ve, OVe = {}, {}, {}, {}
for (l, j) in heads:
    w1 = W[f"ln1_w.{l}"]; s = sl(j)
    qe = W[f"W_q.{l}"][s] * w1[None, :]     # (64,384) acting on normalized residual
    ke = W[f"W_k.{l}"][s] * w1[None, :]
    ve = W[f"W_v.{l}"][s] * w1[None, :]
    o = W[f"W_o.{l}"][:, s]                 # (384,64)
    Qe[(l, j)], Ke[(l, j)], Ve[(l, j)] = qe, ke, ve
    OVe[(l, j)] = o @ ve                    # (384,384): normalized residual -> residual update

print("head |Qe| |Ke| |M|_2 |M|_F sym(M) |OV|_F top1_energy_frac")
for (l, j) in heads:
    M = Qe[(l, j)].T @ Ke[(l, j)]
    sM = np.linalg.svd(M, compute_uv=False)
    sym = np.linalg.norm((M + M.T) / 2) / np.linalg.norm(M)
    sO = np.linalg.svd(OVe[(l, j)], compute_uv=False)
    print(f"L{l}H{j} {np.linalg.norm(Qe[(l,j)]):6.2f} {np.linalg.norm(Ke[(l,j)]):6.2f} "
          f"{sM[0]:7.3f} {np.linalg.norm(M):7.3f} {sym:.2f} {np.linalg.norm(OVe[(l,j)]):7.2f} "
          f"{sO[0]**2 / np.sum(sO**2):.2f}")

def comp(X, Y):
    return np.linalg.norm(X @ Y) / (np.linalg.norm(X) * np.linalg.norm(Y))

print("composition: later head reads earlier head's output via K / Q / V (top 3 earlier heads)")
for (lb, jb) in heads:
    if lb == 0:
        continue
    res = {}
    for typ, X in [("K", Ke[(lb, jb)]), ("Q", Qe[(lb, jb)]), ("V", Ve[(lb, jb)])]:
        sc = sorted([(comp(X, OVe[(la, ja)]), (la, ja)) for (la, ja) in heads if la < lb], reverse=True)
        res[typ] = " ".join(f"L{a}H{b}:{s:.2f}" for s, (a, b) in sc[:3])
    print(f"L{lb}H{jb} K<-[{res['K']}] Q<-[{res['Q']}] V<-[{res['V']}]")
```
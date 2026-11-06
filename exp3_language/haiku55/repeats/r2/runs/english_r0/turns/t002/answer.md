The first run showed sharp QK circuits in layers 1 to 3 and in L0H2, and near-uniform attention in L0H0, L0H1 and L0H5. Next I'll measure how strongly each head's output feeds into later heads' queries, keys and values. This is weight-only composition, with no forward pass.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
Qb={};Kb={};Vb={};OVe={}
for l in range(4):
    g=W[f"ln1_w.{l}"]
    for j in range(6):
        sl=slice(64*j,64*(j+1))
        Qb[(l,j)]=W[f"W_q.{l}"][sl]*g[None,:]
        Kb[(l,j)]=W[f"W_k.{l}"][sl]*g[None,:]
        Vb[(l,j)]=W[f"W_v.{l}"][sl]*g[None,:]
        OVe[(l,j)]=W[f"W_o.{l}"][:,sl]@Vb[(l,j)]
fn=lambda M: np.linalg.norm(M)
H=[(l,j) for l in range(4) for j in range(6)]
def comp(Bmat, A):
    return fn(Bmat@OVe[A])/(fn(Bmat)*fn(OVe[A]))
for name,Bd in [("K",Kb),("Q",Qb),("V",Vb)]:
    M=np.full((24,24),np.nan)
    for ia,A in enumerate(H):
        for ib,B in enumerate(H):
            if A[0]<B[0]:
                M[ia,ib]=comp(Bd[B],A)
    print(f"== {name}-composition (rows=source A, cols=target B); random baseline ~0.05")
    print("      "+" ".join(f"L{b[0]}H{b[1]}".rjust(5) for b in H))
    for ia,A in enumerate(H):
        row=" ".join(("  .  " if np.isnan(x) else f"{x:5.2f}") for x in M[ia])
        print(f"L{A[0]}H{A[1]}".ljust(6)+row)
    pairs=[(M[ia,ib],H[ia],H[ib]) for ia in range(24) for ib in range(24) if not np.isnan(M[ia,ib])]
    pairs.sort(key=lambda t:-t[0])
    print("top:", [(f"L{a[0]}H{a[1]}->L{b[0]}H{b[1]}", round(float(s),3)) for s,a,b in pairs[:12]])
```
L0H2's QK is a clean rotation with unit-modulus complex eigenvalue pairs, so it is a sharp relative-position head. L3H1 also sends 41% of its write energy into the logit subspace, so it is a direct-logit head, and its keys and values read L0H2-related subspaces. Next I'll run an induction-style test: eigenvalues of M_b·OV_a over the shared residual basis.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
HD=64
def hd(l,j):
    s=slice(j*HD,(j+1)*HD); D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][s]@D, W[f'W_k.{l}'][s]@D, W[f'W_v.{l}'][s]@D, W[f'W_o.{l}'][:,s])
OV={}; MQK={}
for l in range(4):
    for j in range(6):
        q,k,v,o=hd(l,j); OV[(l,j)]=o@v; MQK[(l,j)]=q.T@k/8
def score(Mb,OVa):
    C=Mb@OVa
    ev=np.linalg.eigvals(C)
    # positive real part mass relative to total modulus; plus largest real positive eig
    return ev.real.sum()/np.abs(ev).sum(), ev.real.max(), np.linalg.norm(C)
print("pair (a -> b): copy-score = sum Re(eig)/sum|eig| of M_b @ OV_a ; maxRe ; fro   [random ~0]")
rows=[]
for a in [(0,j) for j in range(6)]+[(1,j) for j in range(6)]+[(2,j) for j in range(6)]:
    for b in [(l,j) for l in range(a[0]+1,4) for j in range(6)]:
        s,m,f=score(MQK[b],OV[a])
        rows.append((s,m,f,a,b))
rows.sort(key=lambda r:-r[0])
print("top 25 by copy-score:")
for r in rows[:25]: print("L%dH%d -> L%dH%d  cs=%.3f maxRe=%.3f fro=%.2f"%(r[3][0],r[3][1],r[4][0],r[4][1],r[0],r[1],r[2]))
print("bottom 8:")
for r in rows[-8:]: print("L%dH%d -> L%dH%d  cs=%.3f maxRe=%.3f fro=%.2f"%(r[3][0],r[3][1],r[4][0],r[4][1],r[0],r[1],r[2]))
print("\nFrom L0H2 to every later head:")
for b in [(l,j) for l in range(1,4) for j in range(6)]:
    s,m,f=score(MQK[b],OV[(0,2)])
    print("L0H2 -> L%dH%d cs=%.3f maxRe=%.3f fro=%.3f"%(b[0],b[1],s,m,f))
```
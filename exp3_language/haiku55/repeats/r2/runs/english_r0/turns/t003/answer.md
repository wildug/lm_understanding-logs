The L0 broad heads (H0, H1, H4, H5) feed strongly into L1 (about 0.5), but there are no strong composition links from L1 to L2 or L3, so no clear induction circuit shows up yet. Next I'll check whether the MLPs feed the attention heads, and whether each QK circuit matches similar vectors (symmetric part) or not.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
Qb={};Kb={};Vb={}
for l in range(4):
    g=W[f"ln1_w.{l}"]
    for j in range(6):
        sl=slice(64*j,64*(j+1))
        Qb[(l,j)]=W[f"W_q.{l}"][sl]*g[None,:]
        Kb[(l,j)]=W[f"W_k.{l}"][sl]*g[None,:]
        Vb[(l,j)]=W[f"W_v.{l}"][sl]*g[None,:]
H=[(l,j) for l in range(4) for j in range(6)]
fn=np.linalg.norm
print("== MLP-output composition into attention (rows=MLP l, cols=head B in layer>l); baseline~0.05")
for name,Bd in [("K",Kb),("Q",Qb),("V",Vb)]:
    print(f"-- {name}")
    print("        "+" ".join(f"L{b[0]}H{b[1]}".rjust(5) for b in H))
    for l in range(3):
        Wp=W[f"W_proj.{l}"]
        row=[]
        for B in H:
            if B[0]>l:
                row.append(f"{fn(Bd[B]@Wp)/(fn(Bd[B])*fn(Wp)):5.2f}")
            else:
                row.append("  .  ")
        print(f"MLP{l}".ljust(8)+" ".join(row))
print("== QK analysis: symmetric-part eigenvalues, energy shares, cos(u1,v1) of top singular pair")
for (l,j) in H:
    QK=Qb[(l,j)].T@Kb[(l,j)]
    S=(QK+QK.T)/2
    ev=np.linalg.eigvalsh(S)
    U,s,Vt=np.linalg.svd(QK)
    cos1=float(U[:,0]@Vt[0])
    print(f"L{l}H{j}: symEig top={np.round(ev[-3:][::-1],2)} bottom={np.round(ev[:2],2)} |S|/|QK|={fn(S)/fn(QK):.2f} sv1share={s[0]**2/np.sum(s**2):.2f} sv3share={np.sum(s[:3]**2)/np.sum(s**2):.2f} cos(u1,v1)={cos1:.2f}")
```
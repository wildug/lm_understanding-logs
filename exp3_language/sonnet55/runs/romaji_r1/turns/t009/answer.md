<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
rng=np.random.default_rng(0)
def parts(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    q=W[f'W_q.{l}'][s]*g1; k=W[f'W_k.{l}'][s]*g1; v=W[f'W_v.{l}'][s]*g1; o=W[f'W_o.{l}'][:,s]
    return q,k,v,o
q3,k3,v3,o3=parts(0,3)
OV3=o3@v3
u,s,vt=np.linalg.svd(OV3)
for r in (20,28,36):
    T=vt[:r].T; O3=OV3@T
    print("== T dim",r)
    for l in (1,2,3):
        row=[]
        for j in range(6):
            q,k,v,o=parts(l,j); QK=q.T@k
            A=T.T@QK@O3
            tr=np.trace(A)
            # null: random rotations of the T basis on one side (T-> T P)
            nulls=[]
            for _ in range(300):
                P,_=np.linalg.qr(rng.standard_normal((r,r)))
                nulls.append(np.trace(A@P))
            z=(tr-np.mean(nulls))/np.std(nulls)
            row.append("%.1f"%z)
        print("L%d z-scores of induction trace:"%l,row)
# energy fractions: Q in T, K in H3-out space, V in T
T=vt[:28].T; O3o=u[:,:28]
print("energy fraction of Wq in T, Wk in H3out, Wv in T (base .073)")
for l in (1,2,3):
    for j in range(6):
        q,k,v,o=parts(l,j)
        f=lambda M,B:(np.linalg.norm(M@B)**2)/np.linalg.norm(M)**2
        print(l,j,"Q|T %.2f  K|H3out %.2f  V|T %.2f  Q|H3out %.2f K|T %.2f"%(f(q,T),f(k,O3o),f(v,T),f(q,O3o),f(k,T)))
```
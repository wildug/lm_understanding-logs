```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
def topdir(M): return np.linalg.svd(M)[2][0]
Wq3,Wk3,Wv3,Wo3=head(0,3)
T=rowsp(Wv3,24)
kstar=topdir(head(0,1)[1]); k5=topdir(head(0,5)[1])
print("k* in T:",np.linalg.norm(T.T@kstar)**2," k5 in T:",np.linalg.norm(T.T@k5)**2)
for (L,j) in [(1,0),(1,1),(1,5),(2,0),(2,4)]:
    Wq,Wk,Wv,Wo=head(L,j); QK=Wq.T@Wk/8
    M2=T.T@QK@T
    Sy=(M2+M2.T)/2; es,ev=np.linalg.eigh(Sy)
    print(f"L{L}H{j} TxT sym eig:",es[:5],"...",es[-5:])
    sv=np.linalg.svd(M2,compute_uv=False); print("   TxT sv",sv[:8])
    U,S,Vt=np.linalg.svd(M2)
    print("   top pair u.v",[round(float(U[:,k]@Vt[k]),2) for k in range(5)])
    # where does top singular pair live: map back to residual and check alignment with k*, k5
    for k in range(3):
        u=T@U[:,k]; v=T@Vt[k]
        print(f"   pair{k}: u.k* {u@kstar:.2f} u.k5 {u@k5:.2f} v.k* {v@kstar:.2f} v.k5 {v@k5:.2f}")
```
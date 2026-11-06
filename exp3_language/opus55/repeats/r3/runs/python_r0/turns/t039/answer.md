```python
import numpy as np
hd=64
np.set_printoptions(linewidth=220, precision=2, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
def orth(M,k): U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k]
OV0={j:hm(0,j)[3]@hm(0,j)[2] for j in range(6)}
T=orth(np.concatenate([OV0[1]/np.linalg.norm(OV0[1]),OV0[5]/np.linalg.norm(OV0[5])]),22)
Up,Sp,_=np.linalg.svd(W['W_proj.3'],full_matrices=False); U=Up[:,:30]
heads=[(3,j) for j in range(6)]+[(2,j) for j in range(6)]
C={h:U.T@(hm(*h)[3]@hm(*h)[2])@T.T for h in heads}
names=[f'L{l}H{j}' for l,j in heads]
X=np.array([C[h].ravel()/np.linalg.norm(C[h]) for h in heads])
print(names); print(X@X.T)
# Also: OV map of copy heads compared with prev-token pathway: does L3H5 map T->U similarly to how L0H5 OV maps T-> (its outputs) ... skip
```
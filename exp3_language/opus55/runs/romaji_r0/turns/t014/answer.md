```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
def orth(M,k=None):
    u,s,_=np.linalg.svd(M,full_matrices=False)
    if k is None: k=M.shape[1]
    return u[:,:k]
_,_,v3=np.linalg.svd(OVl(0,3)); _,_,v0=np.linalg.svd(OVl(0,0))
Ptok=orth(np.hstack([v3[:20].T,v0[:12].T]),28)
def cscore(A):
    ev=np.linalg.eigvals(A); return ev.real.sum()/np.abs(ev).sum()
OV={(l,j):OVl(l,j) for l in range(4) for j in range(6)}
QK={(l,j):QKl(l,j) for l in range(4) for j in range(6)}
for lb in [1,2,3]:
    print(f'--- B layer {lb}; rows=A heads, cols=B heads (cscore of Ptok^T QK_B OV_A Ptok)')
    for la in range(lb):
        for a in range(6):
            row=[cscore(Ptok.T@QK[(lb,b)]@OV[(la,a)]@Ptok) for b in range(6)]
            print(f'A=L{la}H{a}', np.array(row))
```
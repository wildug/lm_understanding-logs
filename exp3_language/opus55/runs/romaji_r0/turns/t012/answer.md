```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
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
F=orth(np.hstack([np.linalg.svd(OVl(0,j))[0][:,:2] for j in [1,2,4,5]]),3)
for l in [1,2,3]:
    w=W[f'ln1_w.{l}']; b=W[f'ln1_b.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        qb=W[f'W_q.{l}'][s]@b
        r=qb@(W[f'W_k.{l}'][s]*w)   # key preference vector (applied to x-hat_j)
        QK=QKl(l,j)
        # typical query-dependent key vector norm: use singular values
        sv=np.linalg.svd(QK,compute_uv=False)
        print(f'L{l}H{j} |qb|={np.linalg.norm(qb):.2f} |r|={np.linalg.norm(r):.2f} r in F frac={np.linalg.norm(F.T@r)/np.linalg.norm(r):.2f}  topQKsv={sv[0]:.2f}')
```
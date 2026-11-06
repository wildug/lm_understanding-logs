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
_,_,v3=np.linalg.svd(OVl(0,3)); _,_,v0=np.linalg.svd(OVl(0,0))
Ptok=orth(np.hstack([v3[:20].T,v0[:12].T]),28)
rng=np.random.default_rng(1)
def cscore(A):
    ev=np.linalg.eigvals(A); return ev.real.sum()/np.abs(ev).sum()
for l in [1,2,3]:
    for j in range(6):
        QK=QKl(l,j)
        out=[]
        for a in [0,3]:
            A=Ptok.T@QK@OVl(0,a)@Ptok
            out.append(cscore(A))
        D=Ptok.T@QK@Ptok
        out.append(cscore(D))
        print(f'L{l}H{j} prevtok-match via L0H0 {out[0]:+.2f}  via L0H3 {out[1]:+.2f}  same-token(direct) {out[2]:+.2f}')
# random baseline
R=rng.standard_normal((384,384))
print('rand', cscore(Ptok.T@R@OVl(0,3)@Ptok))
```
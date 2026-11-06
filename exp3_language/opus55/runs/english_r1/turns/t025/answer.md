```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]
    return lw,Q,K
lw0=W['ln1_w.0']
OVu=sum(W['W_o.0'][:,64*j:64*j+64]@(W['W_v.0'][64*j:64*j+64]*lw0) for j in [0,1,4,5])
U,S,Vt=np.linalg.svd(OVu); U3=U[:,:3]
R=np.eye(384)-U3@U3.T
vecs={}
for l in [1,2,3]:
    lw,Q,K=heads(l); lb=W[f'ln1_b.{l}']
    for h in range(6):
        s=slice(64*h,64*h+64)
        qb=W[f'W_q.{l}'][s]@lb
        wk=K[s].T@qb   # direction in (normalized) residual
        wr=R@wk
        vecs[(l,h)]=wr
        print(f'L{l}H{h} |wk|={np.linalg.norm(wk):.2f} outside U3={np.linalg.norm(wr):.2f}  top coords',np.argsort(-np.abs(wr))[:6], np.round(np.sort(np.abs(wr))[::-1][:6],2))
keys=list(vecs)
Mx=np.array([[np.dot(vecs[a],vecs[b])/np.linalg.norm(vecs[a])/np.linalg.norm(vecs[b]) for b in keys] for a in keys])
print(np.round(Mx,2))
```
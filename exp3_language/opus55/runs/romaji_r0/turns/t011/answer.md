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
uq,sq,vk=np.linalg.svd(QKl(0,3))
Ppos=orth(np.hstack([uq[:,:20],vk[:20].T]),30)
_,_,v3=np.linalg.svd(OVl(0,3)); _,_,v0=np.linalg.svd(OVl(0,0))
Ptok=orth(np.hstack([v3[:20].T,v0[:12].T]),28)
F=orth(np.hstack([np.linalg.svd(OVl(0,j))[0][:,:2] for j in [1,2,4,5]]),3)
O3=np.linalg.svd(OVl(0,3))[0][:,:28]; O0=np.linalg.svd(OVl(0,0))[0][:,:20]
print('overlaps: Ppos-Ptok %.2f, F-Ppos %.2f, O3-Ppos %.2f, O3-Ptok %.2f O0-Ptok %.2f'%(np.linalg.norm(Ppos.T@Ptok)**2/28, np.linalg.norm(Ppos.T@F)**2/3, np.linalg.norm(Ppos.T@O3)**2/28, np.linalg.norm(Ptok.T@O3)**2/28,np.linalg.norm(Ptok.T@O0)**2/20))
subs=dict(F=F,Ppos=Ppos,Ptok=Ptok,O3=O3,O0=O0)
print('baseline per dim 1/384 -> F %.3f Ppos %.3f Ptok %.3f O3 %.3f O0 %.3f'%(3/384,30/384,28/384,28/384,20/384))
for l in [1,2,3]:
    for j in range(6):
        QK=QKl(l,j); n=np.linalg.norm(QK)**2
        ks={k:np.linalg.norm(QK@P)**2/n for k,P in subs.items()}
        qs={k:np.linalg.norm(P.T@QK)**2/n for k,P in subs.items()}
        print(f'L{l}H{j} key:',' '.join(f'{k}={v:.2f}' for k,v in ks.items()),' | query:',' '.join(f'{k}={v:.2f}' for k,v in qs.items()))
```
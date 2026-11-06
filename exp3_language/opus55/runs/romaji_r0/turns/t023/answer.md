```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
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
_,s3,v3=np.linalg.svd(OVl(0,3)); _,_,v0=np.linalg.svd(OVl(0,0))
Ptok=orth(np.hstack([v3[:20].T,v0[:12].T]),24)
OV3=OVl(0,3); O3=orth(OV3@Ptok,24)
OV0=OVl(0,0); O0=orth(OV0@Ptok,16)
F=orth(np.hstack([np.linalg.svd(OVl(0,j))[0][:,:2] for j in [1,2,4,5]]),3)
def cscore(A):
    ev=np.linalg.eigvals(A); return ev.real.sum()/np.abs(ev).sum()
for (l,j) in [(3,3),(3,0),(3,4),(3,5),(2,4),(1,1)]:
    QK=QKl(l,j); n=np.linalg.norm(QK)
    blocks={'qTok-kTok':Ptok.T@QK@Ptok,'qTok-kO3':Ptok.T@QK@O3,'qO3-kTok':O3.T@QK@Ptok,'qO3-kO3':O3.T@QK@O3,'qTok-kO0':Ptok.T@QK@O0,'qO0-kO0':O0.T@QK@O0}
    s=' '.join(f'{k}={np.linalg.norm(v)/n:.3f}' for k,v in blocks.items())
    # copying scores with mapping
    c1=cscore(Ptok.T@QK@OV3@Ptok); c2=cscore(Ptok.T@OV3.T@QK@OV3@Ptok); c3=cscore(Ptok.T@QK@Ptok)
    c4=cscore(Ptok.T@OV3.T@QK@Ptok)
    print(f'L{l}H{j}: {s} | induct(qTok~kPrev) {c1:+.2f} prev~prev {c2:+.2f} tok~tok {c3:+.2f} qPrev~kTok {c4:+.2f}')
print('baseline block frac ~ 24/384=%.3f'%(24/384))
```
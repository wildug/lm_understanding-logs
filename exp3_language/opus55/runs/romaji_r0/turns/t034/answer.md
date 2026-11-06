```python
import numpy as np
from sklearn.decomposition import FastICA
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
def orth(M,k):
    u,s,_=np.linalg.svd(M,full_matrices=False); return u[:,:k]
_,_,v3=np.linalg.svd(OVl(0,3)); _,_,v0=np.linalg.svd(OVl(0,0))
Wfc=W['W_fc.0']*W['ln2_w.0']
# token subspace candidates: top right sing vecs of W_fc.0 excluding positional and attention output subspaces
uq3,_,vk3=np.linalg.svd(QKl(0,3)); uq0,_,vk0=np.linalg.svd(QKl(0,0))
Pos=orth(np.hstack([uq3[:,:30],vk3[:30].T,uq0[:,:10],vk0[:10].T]),40)
O3=np.linalg.svd(OVl(0,3))[0][:,:30]; O0=np.linalg.svd(OVl(0,0))[0][:,:20]
F=orth(np.hstack([np.linalg.svd(OVl(0,j))[0][:,:2] for j in [1,2,4,5]]),3)
Excl=orth(np.hstack([Pos,O3,O0,F]),90)
Wr=Wfc-(Wfc@Excl)@Excl.T
_,sr,vr=np.linalg.svd(Wr,full_matrices=False)
print('W_fc.0 residual (excluding pos/attn-out) sv', sr[:50])
# same for MLP0 on Tok
Tok=orth(np.hstack([v3[:28].T,v0[:16].T]),32)
print('W_fc.0 on Tok sv', np.linalg.svd(Wfc@Tok,compute_uv=False))
```
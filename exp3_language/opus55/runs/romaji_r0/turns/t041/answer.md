```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
def orth(M,k):
    u,s,_=np.linalg.svd(M,full_matrices=False); return u[:,:k]
Wfc=W['W_fc.0']*W['ln2_w.0']
uq3,_,vk3=np.linalg.svd(QKl(0,3)); uq0,_,vk0=np.linalg.svd(QKl(0,0))
Fin=np.hstack([np.linalg.svd(OVl(0,j))[2][:4].T for j in [1,2,4,5]])
Fout=np.hstack([np.linalg.svd(OVl(0,j))[0][:,:3] for j in [1,2,4,5]])
for npos,no3,no0 in [(40,30,20),(60,30,20),(80,30,20),(60,40,30),(60,20,10)]:
    Pos=orth(np.hstack([uq3[:,:npos],vk3[:npos].T,uq0[:,:npos//3],vk0[:npos//3].T,Fin]),npos)
    O3=np.linalg.svd(OVl(0,3))[0][:,:no3]; O0=np.linalg.svd(OVl(0,0))[0][:,:no0]
    Excl=orth(np.hstack([Pos,O3,O0,Fout]),npos+no3+no0+6)
    Wr=Wfc-(Wfc@Excl)@Excl.T
    sr=np.linalg.svd(Wr,compute_uv=False)
    print(npos,no3,no0,'excl dim',Excl.shape[1],' sv:',sr[:36])
```
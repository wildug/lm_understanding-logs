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
Pos=orth(np.hstack([uq3[:,:60],vk3[:60].T,uq0[:,:20],vk0[:20].T,Fin]),60)
O3=np.linalg.svd(OVl(0,3))[0][:,:30]; O0=np.linalg.svd(OVl(0,0))[0][:,:20]
Excl=orth(np.hstack([Pos,O3,O0,Fout]),116)
def comp(M): return M-(M@Excl)@Excl.T
_,s1,v1=np.linalg.svd(comp(Wfc),full_matrices=False)
_,s3,v3=np.linalg.svd(comp(OVl(0,3)),full_matrices=False)
_,s0,v0=np.linalg.svd(comp(OVl(0,0)),full_matrices=False)
print('OV3 comp sv', s3[:34]); print('OV0 comp sv', s0[:34])
for k in [20,24,26,28,30,34]:
    A=v1[:k].T; B=v3[:k].T; C=v0[:k].T
    print(k,'principal cos MLP0 vs L0H3V:', np.linalg.svd(A.T@B,compute_uv=False).round(2)[-8:], ' MLP0 vs L0H0V:', np.linalg.svd(A.T@C,compute_uv=False).round(2)[-8:])
```
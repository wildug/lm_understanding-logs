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
QK3=QKl(0,3); QK0=QKl(0,0)
uq3,_,vk3=np.linalg.svd(QK3); uq0,_,vk0=np.linalg.svd(QK0)
Pos=orth(np.hstack([uq3[:,:30],vk3[:30].T,uq0[:,:10],vk0[:10].T]),40)
O3=np.linalg.svd(OVl(0,3))[0][:,:30]; O0=np.linalg.svd(OVl(0,0))[0][:,:20]
Fo=orth(np.hstack([np.linalg.svd(OVl(0,j))[0][:,:2] for j in [1,2,4,5]]),3)
Excl=orth(np.hstack([Pos,O3,O0,Fo]),93)
Wr=Wfc-(Wfc@Excl)@Excl.T
_,sr,vr=np.linalg.svd(Wr,full_matrices=False)
w0=W['ln1_w.0']
# value read spaces (input side) of L0H3 and L0H0 and the stacked
V3=W['W_v.0'][192:256]*w0; V0=W['W_v.0'][0:64]*w0
for nm,V in [('V3',V3),('V0',V0),('V3+V0',np.vstack([V3,V0]))]:
    Vc=V-(V@Excl)@Excl.T  # remove same excluded space
    _,sv,vv=np.linalg.svd(Vc,full_matrices=False)
    print(nm,'complement sv', sv[:34])
    for k in [26,30]:
        A=vr[:k].T; B=vv[:k].T
        c=np.linalg.svd(A.T@B,compute_uv=False)
        print('   k',k,'principal cos MLP0-res vs',nm, c.round(2))
```
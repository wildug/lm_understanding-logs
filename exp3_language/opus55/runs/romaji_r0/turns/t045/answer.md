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
OV3=OVl(0,3); OV0=OVl(0,0); OVc=OVl(3,3)
# reference random directions
rng=np.random.default_rng(0)
R=np.linalg.qr(rng.standard_normal((384,50)))[0]
def scores(v):
    return [np.linalg.norm(QK3@v)+np.linalg.norm(QK3.T@v), np.linalg.norm(QK0@v)+np.linalg.norm(QK0.T@v), np.linalg.norm(OV3@v), np.linalg.norm(OV0@v), np.linalg.norm(OVc@v)]
ref=np.mean([scores(R[:,i]) for i in range(50)],0)
print('random ref', np.array(ref))
for k in range(32):
    sc=np.array(scores(vr[k]))/ref
    print(k, f'{sr[k]:.2f}', 'posQK3 %.1f posQK0 %.1f | V3 %.1f V0 %.1f Vcopy %.1f'%tuple(sc))
```
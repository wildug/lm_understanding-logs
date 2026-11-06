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
w0=W['ln1_w.0']
A=np.vstack([W['W_q.0']*w0,W['W_k.0']*w0,W['W_v.0']*w0,W['W_fc.0']*W['ln2_w.0']])
_,sA,vA=np.linalg.svd(A,full_matrices=False)
Pin=vA[:100].T
U,s,_=np.linalg.svd(W['W_proj.3'])
L=U[:,1:32]
_,sc,vc=np.linalg.svd(L.T@OVl(3,3)@Pin)
Tc=Pin@vc[:24].T    # copy-input token subspace (residual coords)
_,_,v3=np.linalg.svd(OVl(0,3)); _,_,v0=np.linalg.svd(OVl(0,0))
Tok=orth(np.hstack([v3[:28].T,v0[:16].T]),32)
uq3,_,vk3=np.linalg.svd(QKl(0,3)); uq0,_,vk0=np.linalg.svd(QKl(0,0))
Pos=orth(np.hstack([uq3[:,:30],vk3[:30].T,uq0[:,:10],vk0[:10].T]),40)
print('principal cos Tc(24) vs Tok(32):', np.linalg.svd(Tc.T@Tok,compute_uv=False))
print('principal cos Tc(24) vs Pos(40):', np.linalg.svd(Tc.T@Pos,compute_uv=False)[:10])
# extra dims of Tok not in Tc: how positional?
R=Tok-Tc@(Tc.T@Tok); ur,sr,_=np.linalg.svd(R,full_matrices=False)
E=ur[:,:10]
print('residual dirs of Tok outside Tc, norms', sr[:12])
print('their overlap with Pos', np.linalg.norm(Pos.T@E,axis=0)**2)
# how strongly L0H3/L0H0 values read these extra dirs vs Tc
for j in [0,3]:
    OV=OVl(0,j)
    print(f'L0H{j} OV energy on Tc {np.linalg.norm(OV@Tc)**2/np.linalg.norm(OV)**2:.2f}  on extra {np.linalg.norm(OV@E[:,:8])**2/np.linalg.norm(OV)**2:.2f}')
```
```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
fn=np.linalg.norm
w0=W['ln1_w.0']
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
cols=[]
for j,k in [(5,20),(1,10)]:
    Wq,Wk,_,_=hd(0,j); U,S,Vt=np.linalg.svd(Wq.T@Wk); cols+= [U[:,:k],Vt[:k].T]
_,_,vt=np.linalg.svd(hd(0,4)[2]); cols.append(vt[:3].T)
Z=np.linalg.svd(np.hstack(cols),full_matrices=False)[0][:,:24]
Pz=np.eye(384)-Z@Z.T
def vsub(j,k):
    V=hd(0,j)[2]@Pz; _,_,vt=np.linalg.svd(V); return vt[:k].T
for k in [20,24,27,30]:
    A=vsub(1,k);B=vsub(5,k);C=vsub(2,k)
    cAB=np.linalg.svd(A.T@B,compute_uv=False); cAC=np.linalg.svd(A.T@C,compute_uv=False)
    print(f'k={k}: principal cosines H1vsH5',np.round(cAB,2))
    print(f'       H1vsH2',np.round(cAC,2))
# Also the Q/K token parts of L0 heads (outside pos) and W_fc0: compare with H1 V top-30 subspace
A=vsub(1,32)
for nm,M in [('fc0',W['W_fc.0']*W['ln2_w.0']),('Wq0all',W['W_q.0']*w0),('Wk0all',W['W_k.0']*w0)]:
    _,_,vt=np.linalg.svd(M@Pz); B=vt[:40].T
    print(nm,'cosines with H1-V(32):',np.round(np.linalg.svd(A.T@B,compute_uv=False),2))
```
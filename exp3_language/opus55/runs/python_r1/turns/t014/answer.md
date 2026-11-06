```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
fn=np.linalg.norm
w0=W['ln1_w.0']
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
# positional subspace estimate from L0H5 and L0H1 QK (top modes, both sides)
cols=[]
for j,k in [(5,20),(1,10),(4,0)]:
    Wq,Wk,_,_=hd(0,j); U,S,Vt=np.linalg.svd(Wq.T@Wk)
    if k: cols+= [U[:,:k],Vt[:k].T]
_,_,vt=np.linalg.svd(hd(0,4)[2]); cols.append(vt[:3].T)
Z=np.linalg.svd(np.hstack(cols),full_matrices=False)[0]
sz=np.linalg.svd(np.hstack(cols),compute_uv=False); r=(sz>0.3*sz[0]).sum(); print('pos stack sv',np.round(sz[:40],2))
Z=Z[:,:30]
Pz=np.eye(384)-Z@Z.T
for j in range(6):
    s=slice(64*j,64*j+64); V=W['W_v.0'][s]*w0
    sv=np.linalg.svd(V@Pz,compute_uv=False); sv0=np.linalg.svd(V,compute_uv=False)
    print(f'H{j} V*w outside pos: ',np.round(sv[:34],2))
Vs=np.vstack([W['W_v.0'][64*j:64*j+64]*w0 for j in [1,2,5]])
print('stack 1,2,5 outside pos:',np.round(np.linalg.svd(Vs@Pz,compute_uv=False)[:36],2))
# W_fc.0 read of the T-like subspace: spectrum of W_fc.0*ln2w restricted to complement of pos and of L0 head outputs
outs=[]
for j in range(6):
    _,_,Wv,Wo=hd(0,j); u,s,vt=np.linalg.svd(Wo@Wv); outs.append(u[:,:(20 if j in (1,2,5) else 3)])
O=np.linalg.svd(np.hstack(outs+[Z]),full_matrices=False)[0][:,:90]
Po=np.eye(384)-O@O.T
F=W['W_fc.0']*W['ln2_w.0']
print('W_fc.0 outside head-outputs & pos:',np.round(np.linalg.svd(F@Po,compute_uv=False)[:36],1))
print('W_fc.0 full:',np.round(np.linalg.svd(F,compute_uv=False)[:36],1))
```
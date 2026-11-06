```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
score=np.zeros(384)
for l in range(1,4): score+=np.abs(W[f'ln1_b.{l}'])+np.abs(W[f'ln2_b.{l}'])
Uo,So,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
OV3=hp(3,3)[3]@hp(3,3)[2]
Uc,_,_=np.linalg.svd(Uo[:,:28].T@OV3); Cout=Uo[:,:28]@Uc[:,:23]
for ns in [0,10,20,40,60]:
    S=np.argsort(-score)[:ns]
    Mx=np.zeros((384,ns)); 
    for i,d in enumerate(S): Mx[d,i]=1
    Bm=np.hstack([Cout,Mx]); Q,_=np.linalg.qr(Bm)
    Pc=np.eye(384)-Q@Q.T
    s=np.linalg.svd(Pc@W['W_proj.3'],compute_uv=False)
    s2=np.linalg.svd(Pc@W['W_proj.2'],compute_uv=False)
    print(ns,'proj3 residual sv',s[:16].round(2),' | proj2 residual sv',s2[:8].round(2))
# compare with W_proj.3 columns randomly permuted baseline? Instead print ratio s/s.median
```
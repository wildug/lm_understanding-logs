```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
score=np.zeros(384)
for l in range(1,4): score+=np.abs(W[f'ln1_b.{l}'])+np.abs(W[f'ln2_b.{l}'])
OV3=hp(3,3)[3]@hp(3,3)[2]
# copy space from OV3 directly, excluding massive coords
for ns in [10,20,40]:
    S=np.argsort(-score)[:ns]
    keep=np.setdiff1d(np.arange(384),S)
    B=OV3[keep]; A=W['W_proj.3'][keep]
    Ub,Sb,_=np.linalg.svd(B,full_matrices=False)
    print(ns,'OV3 (non-special rows) sv',Sb[:30].round(2))
    for kc in [20,23,26]:
        Cq=Ub[:,:kc]
        Ar=A-Cq@(Cq.T@A)
        s=np.linalg.svd(Ar,compute_uv=False)
        print('   remove top',kc,'OV3 dirs -> proj3 residual sv',s[:14].round(2), ' proj3 energy frac in those dirs %.2f'%(np.linalg.norm(Cq.T@A)**2/np.linalg.norm(A)**2))
    print('   proj3 (non-special rows) sv', np.linalg.svd(A,compute_uv=False)[:32].round(1))
```
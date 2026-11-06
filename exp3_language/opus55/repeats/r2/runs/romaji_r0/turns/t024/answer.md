```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def top(v,k=6): 
    idx=np.argsort(-np.abs(v))[:k]; return [(int(i),round(float(v[i]),2)) for i in idx]
# no coordinate removal: use L3H3 copy space
Uo,So,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
R=Uo[:,:40]
Wq,Wk,Wv,Wo=hp(3,3); C=R.T@Wo@Wv
Uc,Sc,_=np.linalg.svd(C,full_matrices=False)
print('copy sv (no removal, R40)',Sc[:30].round(2))
Cdir=R@Uc[:,:23]   # 23 copy output dirs
Pc=np.eye(384)-Cdir@Cdir.T
A=Pc@W['W_proj.3']
Ua,Sa,_=np.linalg.svd(A,full_matrices=False)
print('proj3 after removing copy space', Sa[:20].round(1))
for i in range(8): print(i,Sa[i].round(1),top(Ua[:,i],8))
print('proj3 full', So[:30].round(1))
```
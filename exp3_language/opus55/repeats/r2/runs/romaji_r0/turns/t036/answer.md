```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
score=np.zeros(384)
for l in range(1,4): score+=np.abs(W[f'ln1_b.{l}'])+np.abs(W[f'ln2_b.{l}'])
rn3=np.linalg.norm(W['W_proj.3'],axis=1)
OV3=hp(3,3)[3]@hp(3,3)[2]
for nm,sc in [('lnbias',score),('proj3rows',rn3)]:
  for ns in [10,20,40]:
    S=np.argsort(-sc)[:ns]; 
    A=W['W_proj.3'].copy(); A[S]=0
    Ua,Sa,_=np.linalg.svd(A,full_matrices=False)
    B=OV3.copy(); B[S]=0
    R=Ua[:,:40]
    Uc,Sc,_=np.linalg.svd(R.T@B,full_matrices=False)
    Cout=R@Uc[:,:23]
    fr=np.array([np.linalg.norm(Cout.T@Ua[:,i])**2 for i in range(30)])
    # generic-ness: energy on top-10 lnbias coords (excluding removed)
    print(nm,ns,'sv',Sa[:28].round(1))
    print('      in-copy',fr[:28].round(2))
    print('      copy sv',Sc[:26].round(2))
```
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
rn=np.linalg.norm(W['W_proj.3'],axis=1); order=np.argsort(-rn); rem=order[:40]
A=W['W_proj.3'].copy(); A[rem]=0
Ua,Sa,_=np.linalg.svd(A,full_matrices=False); R=Ua[:,:23]
OV3=hp(3,3)[3]@hp(3,3)[2]
_,S,Vt=np.linalg.svd(R.T@OV3); Vin=Vt[:23].T
# L0H3 and L0H0 V input spaces (in z coords at layer 0)
for (l,j) in [(0,3),(0,0)]:
    Wv=hp(l,j)[2]
    _,s,vt=np.linalg.svd(Wv)
    for k in [10,20,30,40]:
        c=np.linalg.svd(vt[:k]@Vin,compute_uv=False)
        print(f'L{l}H{j} V top{k} vs copy-in23 cos:',c.round(2))
# copy Vin vs L3H3 Q-side input (query reads current token) 
Wq,Wk,Wv,Wo=hp(3,3)
_,s,vt=np.linalg.svd(Wq)
for k in [23,30,40]:
    print('L3H3 Wq top',k,'vs Vin', np.linalg.svd(vt[:k]@Vin,compute_uv=False).round(2))
```
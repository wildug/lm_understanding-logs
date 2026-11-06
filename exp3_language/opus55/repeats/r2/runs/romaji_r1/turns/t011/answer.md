```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
QKs={}; OVs={}
for l in range(4):
    for j in range(6):
        q,k,v,o=H(l,j); QKs[(l,j)]=(q.T@k).ravel(); OVs[(l,j)]=(o@v).ravel()
keys=list(QKs)
def cosm(D):
    X=np.stack([D[k]/np.linalg.norm(D[k]) for k in keys]); return X@X.T
C=cosm(QKs); print("QK cos sim (rows L0H0..L3H5):"); print(C)
C2=cosm(OVs); print("OV cos sim:"); print(C2)
```
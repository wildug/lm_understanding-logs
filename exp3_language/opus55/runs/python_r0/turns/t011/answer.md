```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs)
for kp in [0,15,21,25,30,40]:
    P=Vt[:kp].T
    Pc=np.eye(384)-P@P.T
    for heads_ in [[1,5],[1],[5],[0,1,2,3,4,5]]:
        Vs=np.vstack([g('W_v.0',j) for j in heads_])
        s=np.linalg.svd(Vs@Pc,compute_uv=False)
        print('kp',kp,'heads',heads_,np.round(s[:36],2))
```
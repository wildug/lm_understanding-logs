```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
U,S,Vt=svd(QKs); print('QK(1,5) stacked sv',np.round(S[:50],2))
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
U2,S2,Vt2=svd(Vs); print('V(1,5) stacked sv',np.round(S2[:50],2))
for kp in [10,20,30]:
    for kt in [20,25,30]:
        P=Vt[:kp].T;T=Vt2[:kt].T
        print(kp,kt,'max cos P vs T',np.round(np.linalg.svd(P.T@T,compute_uv=False)[:5],2))
```
```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Pc=np.eye(384)-P@P.T
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
Wf=W['W_fc.0']*W['ln2_w.0']
for j in [1,5,2,3]:
    s=np.linalg.svd(OVh(j)@Pc,compute_uv=False)
    print(f'OV L0H{j} (P removed) sv:',np.round(s[:36],2))
# MLP0 reading OV outputs of head 1 and 5 over all non-P input
for j in [1,5]:
    s=np.linalg.svd(Wf@OVh(j)@Pc,compute_uv=False); print(f'MLP0 x OV{j} (P removed):',np.round(s[:36],1))
```
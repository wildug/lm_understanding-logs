```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
_,s3,v3=np.linalg.svd(OVl(0,3))
_,s0,v0=np.linalg.svd(OVl(0,0))
print('s3',s3[:12]); print('s0',s0[:12])
for j in [1,2,4,5,0,3]:
    u,s,vt=np.linalg.svd(QKl(0,j))
    k=vt[0]; q=u[:,0]
    print(f'L0H{j} k on V3 dirs:', (v3[:12]@k), ' on V0 dirs:', (v0[:8]@k))
    print(f'      q on V3 dirs:', (v3[:12]@q))
# Overlap of V3 and V0 top dirs
print('V3 vs V0 top-8 overlap'); print(np.abs(v3[:8]@v0[:8].T))
```
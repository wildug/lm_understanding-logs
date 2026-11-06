```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
w=W['ln1_w.0']
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
U={}
for j in range(6):
    u,sv,vt=np.linalg.svd(OVl(0,j))
    U[j]=(u[:,:6],sv[:6],vt[:6])
    print(j,sv[:8])
# overlaps of top-3 output dirs
for a in [1,2,4,5,3,0]:
    for b in [1,2,4,5,3,0]:
        print(f'{a}-{b}: ', np.abs(U[a][0][:,:3].T@U[b][0][:,:3]).round(2).tolist())
```
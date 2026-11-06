```python
import numpy as np
d=W['ln1_w.3']
for j in range(6):
    s=slice(64*j,64*j+64)
    OV=W['W_o.3'][:,s]@(W['W_v.3'][s]*d)
    sv=np.linalg.svd(OV,compute_uv=False)
    print('L3H',j,'OV sv',np.round(sv[:45],2))
U,S,Vt=np.linalg.svd(W['W_proj.3'],full_matrices=False)
P=U[:,:40]
s=slice(64,128)
OV=W['W_o.3'][:,s]@(W['W_v.3'][s]*d)
print('L3H1 OV projected to proj3 top40, sv',np.round(np.linalg.svd(P.T@OV,compute_uv=False)[:40],2))
# per proj3 direction: how much L3H1 writes in each of top 40 directions
print('L3H1 write energy per proj3 dir',np.round(np.linalg.norm(U[:,:40].T@OV,axis=1),2))
```
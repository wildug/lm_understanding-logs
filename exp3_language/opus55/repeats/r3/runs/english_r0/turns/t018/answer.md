```python
import numpy as np
np.set_printoptions(linewidth=200)
U,S,Vt=np.linalg.svd(W['W_proj.3'],full_matrices=False)
Lg=U[:,1:28]
s=slice(64,128); d=W['ln1_w.3']
OV=W['W_o.3'][:,s]@(W['W_v.3'][s]*d)
print('copy head OV in logit dims sv',np.round(np.linalg.svd(Lg.T@OV,compute_uv=False),2))
for nm in ['W_proj.2','W_proj.1','W_proj.0']:
    print(nm,'in logit dims sv',np.round(np.linalg.svd(Lg.T@W[nm],compute_uv=False),2))
for j in [0,2,3,4,5]:
    sl=slice(64*j,64*j+64); OVj=W['W_o.3'][:,sl]@(W['W_v.3'][sl]*d)
    print('L3H',j,'in logit dims sv',np.round(np.linalg.svd(Lg.T@OVj,compute_uv=False)[:10],2))
# per-direction energy of copy head across dirs 1..27 ordered
e=np.linalg.norm(Lg.T@OV,axis=1); print('copy head per dir 1..27',np.round(e,2))
```
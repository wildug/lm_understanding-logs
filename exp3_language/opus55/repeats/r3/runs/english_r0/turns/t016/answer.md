```python
import numpy as np
np.set_printoptions(linewidth=200)
s=slice(64,128); d=W['ln1_w.3']
for nm in ['W_v.3','W_q.3','W_k.3']:
    sv=np.linalg.svd(W[nm][s]*d,compute_uv=False); print(nm,'L3H1 sv',np.round(sv,2))
OV=W['W_o.3'][:,s]@(W['W_v.3'][s]*d)
sv=np.linalg.svd(OV,compute_uv=False); print('OV ratios',np.round(sv[1:40]/sv[:39],2))
U,S,Vt=np.linalg.svd(W['W_proj.3'],full_matrices=False)
# OV restricted to proj3 logit space (top 28) and its singular values ratio
for k in [24,28,31]:
    sv=np.linalg.svd(U[:,:k].T@OV,compute_uv=False); print(k,np.round(sv,2))
```
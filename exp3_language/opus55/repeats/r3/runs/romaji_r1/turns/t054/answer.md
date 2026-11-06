```python
import numpy as np
def colsp(M,k): return np.linalg.svd(M,full_matrices=False)[0][:,:k]
P3=colsp(W['W_proj.3'],40)
P2=colsp(W['W_proj.2'],80)
w=W['ln1_w.3']
OV33=W['W_o.3'][:,192:256]@(W['W_v.3'][192:256]*w)
O33=colsp(OV33,40)
OV34=W['W_o.3'][:,256:320]@(W['W_v.3'][256:320]*w)
O34=colsp(OV34,40)
np.set_printoptions(linewidth=220,precision=2,suppress=True)
print('proj3(40) vs L3H3 OV(40):', np.round(np.linalg.svd(P3.T@O33,compute_uv=False),2))
print('proj3(40) vs L3H4 OV(40):', np.round(np.linalg.svd(P3.T@O34,compute_uv=False),2))
print('proj3(40) vs proj2(80):', np.round(np.linalg.svd(P3.T@P2,compute_uv=False),2))
print('L3H3 OV sv', np.round(np.linalg.svd(OV33,compute_uv=False)[:40],2))
```
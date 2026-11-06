```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
cols=[]
for a in range(6):
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    u,s,_=np.linalg.svd(OV); cols.append(u[:,s>0.2])
C=np.linalg.qr(np.hstack(cols))[0]
T=np.linalg.svd(Fc-Fc@C@C.T,full_matrices=False)[2][:25].T
OV3=W['W_o.0'][:,192:256]@(W['W_v.0'][192:256]*w0)
OV0=W['W_o.0'][:,0:64]@(W['W_v.0'][0:64]*w0)
# map token subspace through OV3: prev-token representation
P3=OV3@T   # 384x25 : prev-token image of token basis
P0=OV0@T
print('OV3 on tokens sv', np.round(np.linalg.svd(P3,compute_uv=False),2))
print('OV0 on tokens sv', np.round(np.linalg.svd(P0,compute_uv=False),2))
print('MLP0 cur-token sv', np.round(np.linalg.svd(Fc@T,compute_uv=False),1))
print('MLP0 prev-token (via OV3) sv', np.round(np.linalg.svd(Fc@P3,compute_uv=False),1))
print('MLP0 prev2 (via OV0) sv', np.round(np.linalg.svd(Fc@P0,compute_uv=False),1))
```
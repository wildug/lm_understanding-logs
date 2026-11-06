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
w=W['ln1_w.3']
OV33=W['W_o.3'][:,192:256]@(W['W_v.3'][192:256]*w)
Y=OV33@T
uy,sy,_=np.linalg.svd(Y,full_matrices=False)
print('copy-head token outputs sv', np.round(sy,2))
Up,sp,_=np.linalg.svd(W['W_proj.3'])
for k in [21,24,26,28,32]:
    c=np.linalg.svd(Up[:,:k].T@uy,compute_uv=False)
    print(k, np.round(c,2))
# what L3H3's V reads: fraction of V energy in T vs elsewhere
V=W['W_v.3'][192:256]*w
print('L3H3 V energy in T25: %.3f (rand %.3f)'%(np.linalg.norm(V@T)**2/np.linalg.norm(V)**2, 25/384))
```
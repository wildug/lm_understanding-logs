```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
cols=[]
ks={0:20,1:3,2:3,3:45,4:3,5:4}
for a in range(6):
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    u,s,_=np.linalg.svd(OV); cols.append(u[:,:ks[a]])
C=np.linalg.qr(np.hstack(cols))[0]
print('removed dims',C.shape[1])
Fc=W['W_fc.0']*w2
Fr=Fc-Fc@C@C.T
s=np.linalg.svd(Fr,compute_uv=False)
print(np.round(s[:50],2))
rng=np.random.default_rng(0)
R=rng.normal(0,0.02,Fc.shape)*w2; R=R-R@C@C.T
print('rand',np.round(np.linalg.svd(R,compute_uv=False)[:3],2))
# also in the removed (attn-output) space
s2=np.linalg.svd(Fc@C,compute_uv=False); print('attn-space part', np.round(s2[:40],2))
```
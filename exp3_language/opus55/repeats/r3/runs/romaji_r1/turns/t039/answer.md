```python
import numpy as np
w0=W['ln1_w.0']
H3V=W['W_v.0'][192:256]*w0; H0V=W['W_v.0'][0:64]*w0
QK3=np.vstack([W['W_q.0'][192:256]*w0,W['W_k.0'][192:256]*w0])
def rd(M,v): return np.linalg.norm(M@v)/np.linalg.norm(M)*np.sqrt(384)
for a in range(6):
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    u,s,_=np.linalg.svd(OV)
    print(a, ' '.join(f'{s[i]:.2f}:V3 {rd(H3V,u[:,i]):.1f}/V0 {rd(H0V,u[:,i]):.1f}/QK3 {rd(QK3,u[:,i]):.1f}' for i in range(8)))
# random direction baseline
rng=np.random.default_rng(0); r=rng.normal(size=384); r/=np.linalg.norm(r)
print('rand', rd(H3V,r), rd(QK3,r))
```
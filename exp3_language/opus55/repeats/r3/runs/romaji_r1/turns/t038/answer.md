```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
H3V=W['W_v.0'][192:256]*w0; H0V=W['W_v.0'][0:64]*w0
QK3=np.vstack([W['W_q.0'][192:256]*w0,W['W_k.0'][192:256]*w0])
QK0=np.vstack([W['W_q.0'][0:64]*w0,W['W_k.0'][0:64]*w0])
V5=np.vstack([W['W_v.0'][64*a:64*a+64]*w0 for a in [1,2,4,5]])
def rd(M,v): return np.linalg.norm(M@v)/np.linalg.norm(M)*np.sqrt(384)
for thr in [10,0.8,0.6]:
    cols=[]
    for a in range(6):
        sa=slice(64*a,64*a+64)
        OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
        u,s,_=np.linalg.svd(OV); cols.append(u[:,s>thr])
    C=np.linalg.qr(np.hstack(cols))[0] if sum(c.shape[1] for c in cols)>0 else np.zeros((384,0))
    Fr=Fc-Fc@C@C.T
    u,s,vt=np.linalg.svd(Fr,full_matrices=False)
    print('thr',thr,C.shape[1])
    print(' '.join(f'{i+1}:{s[i]:.1f}/V3 {rd(H3V,vt[i]):.1f}/V0 {rd(H0V,vt[i]):.1f}/QK3 {rd(QK3,vt[i]):.1f}/V5 {rd(V5,vt[i]):.1f}' for i in range(20,32)))
```
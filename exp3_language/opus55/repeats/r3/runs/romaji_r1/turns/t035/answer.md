```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
H3V=W['W_v.0'][192:256]*w0; H0V=W['W_v.0'][0:64]*w0
w1=W['ln1_w.1']; L1all=np.vstack([W[f'W_{m}.1']*w1 for m in 'qkv'])
def rd(M,v): return np.linalg.norm(M@v)/np.linalg.norm(M)*np.sqrt(384)
for thr in [0.6,0.4,0.1,0.05,0.02]:
    cols=[]
    for a in range(6):
        sa=slice(64*a,64*a+64)
        OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
        u,s,_=np.linalg.svd(OV); cols.append(u[:,s>thr])
    C=np.linalg.qr(np.hstack(cols))[0]
    Fr=Fc-Fc@C@C.T
    u,s,vt=np.linalg.svd(Fr,full_matrices=False)
    print(thr, C.shape[1], ' '.join(f'{i+1}:{s[i]:.1f}/{rd(H3V,vt[i]):.1f}/{rd(H0V,vt[i]):.1f}' for i in range(21,30)))
```
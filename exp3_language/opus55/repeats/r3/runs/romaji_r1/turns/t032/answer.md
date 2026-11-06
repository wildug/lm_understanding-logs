```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
V3=W['W_v.0'][192:256]*w0
R3=np.linalg.svd(V3)[2][:40].T
V0=W['W_v.0'][0:64]*w0
R0v=np.linalg.svd(V0)[2][:25].T
for thr in [None,0.4,0.2]:
    if thr is None: Fr=Fc
    else:
        cols=[]
        for a in range(6):
            sa=slice(64*a,64*a+64)
            OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
            u,s,_=np.linalg.svd(OV); cols.append(u[:,s>thr])
        C=np.linalg.qr(np.hstack(cols))[0]
        Fr=Fc-Fc@C@C.T
    u,s,vt=np.linalg.svd(Fr,full_matrices=False)
    ov=[np.linalg.norm(R3.T@vt[i])**2 for i in range(40)]
    print(thr, ' '.join(f'{i+1}:{s[i]:.1f}/{ov[i]:.2f}' for i in range(18,36)))
# Also direct: principal cosines between H3's V rowspace (top 40) and MLP0 full rowspace top 60
B=np.linalg.svd(Fc)[2][:80].T
print(np.round(np.linalg.svd(R3.T@B,compute_uv=False),2))
```
```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
for thr in [0.05,0.1,0.2,0.4]:
    cols=[]
    for a in range(6):
        sa=slice(64*a,64*a+64)
        OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
        u,s,_=np.linalg.svd(OV); cols.append(u[:,s>thr])
    C=np.linalg.qr(np.hstack(cols))[0]
    Fr=Fc-Fc@C@C.T
    s=np.linalg.svd(Fr,compute_uv=False)
    r=s[:-1]/s[1:]
    print(thr, C.shape[1], np.round(s[15:34],2), ' biggest gap idx (1-based) in 10..40:', 10+np.argmax(r[9:40])+1, round(r[9:40].max(),3))
```
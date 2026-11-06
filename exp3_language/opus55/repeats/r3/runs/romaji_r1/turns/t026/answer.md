```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
cols=[]
for a in range(6):
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    u,s,_=np.linalg.svd(OV); cols.append(u[:,s>0.1])
C=np.linalg.qr(np.hstack(cols))[0]
Fr=Fc-Fc@C@C.T
Tm=np.linalg.svd(Fr,full_matrices=False)[2][:25].T
for a in range(6):
    sa=slice(64*a,64*a+64)
    V=W['W_v.0'][sa]*w0
    OV=W['W_o.0'][:,sa]@V
    u,s,vt=np.linalg.svd(OV)
    # input dirs in n/residual coords: vt rows act on n (since OV includes w0)
    print(a, ' '.join(f'{s[i]:.2f}:tok{np.linalg.norm(Tm.T@vt[i])**2:.2f}' for i in range(6)))
# random expectation of overlap: 25/384
print('rand', 25/384)
```
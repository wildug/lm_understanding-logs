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
Fr=Fc-Fc@C@C.T
Tm=np.linalg.svd(Fr,full_matrices=False)[2][:25].T
def M(l,h):
    w=W[f'ln1_w.{l}']; s=slice(64*h,64*h+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
for l in [1,2,3]:
    for h in range(6):
        A=Tm.T@M(l,h)@Tm; S=(A+A.T)/2
        e=np.linalg.eigvalsh(S)
        print(f'L{l}H{h}', np.round(e,2))
```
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
u,s,vt=np.linalg.svd(Fr,full_matrices=False)
w1=W['ln1_w.1']
L1all=np.vstack([W[f'W_{m}.1']*w1 for m in 'qkv'])
L1fc=W['W_fc.1']*W['ln2_w.1']
H3V=W['W_v.0'][192:256]*w0; H0V=W['W_v.0'][0:64]*w0
QK3=np.vstack([W['W_q.0'][192:256]*w0,W['W_k.0'][192:256]*w0])
def rd(M,v): return np.linalg.norm(M@v)/np.linalg.norm(M)*np.sqrt(384)
for i in range(36):
    v=vt[i]
    print(i+1, f'{s[i]:.2f}', ' L1qkv %.2f  L1fc %.2f  H3V %.2f  H0V %.2f  H3QK %.2f'%(rd(L1all,v),rd(L1fc,v),rd(H3V,v),rd(H0V,v),rd(QK3,v)))
```
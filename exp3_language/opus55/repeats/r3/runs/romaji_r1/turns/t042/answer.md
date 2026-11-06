```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
H3V=W['W_v.0'][192:256]*w0; H0V=W['W_v.0'][0:64]*w0
QK3=np.vstack([W['W_q.0'][192:256]*w0,W['W_k.0'][192:256]*w0])
w1=W['ln1_w.1']
L1V=W['W_v.1']*w1; L1Q=W['W_q.1']*w1; L1K=W['W_k.1']*w1
F1=W['W_fc.1']*W['ln2_w.1']
def rd(M,v): return np.linalg.norm(M@v)/np.linalg.norm(M)*np.sqrt(384)
cols=[]
for a in range(6):
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    u,s,_=np.linalg.svd(OV); cols.append(u[:,s>0.15])
cols.append(np.linalg.svd(W['W_proj.0'])[0][:,:0])
C=np.linalg.qr(np.hstack(cols))[0]
Fr=Fc-Fc@C@C.T
u,s,vt=np.linalg.svd(Fr,full_matrices=False)
for i in range(18,32):
    v=vt[i]
    print(i+1, f'{s[i]:.2f}', 'H3V %.1f H0V %.1f QK3 %.1f | L1Q %.1f L1K %.1f L1V %.1f L1fc %.1f'%(rd(H3V,v),rd(H0V,v),rd(QK3,v),rd(L1Q,v),rd(L1K,v),rd(L1V,v),rd(F1,v)))
```
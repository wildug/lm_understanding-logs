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
def proj(M,k):
    v=np.linalg.svd(M,full_matrices=False)[2][:k].T; return v@v.T
H3V=W['W_v.0'][192:256]*w0; H0V=W['W_v.0'][0:64]*w0
QK3=np.vstack([W['W_q.0'][192:256]*w0,W['W_k.0'][192:256]*w0])
w1=W['ln1_w.1']
# L1 readers of x0: all Q,K,V of L1 + W_fc.1 -- but these also read other things
for k in [35,45]:
    Psum=proj(H3V,k)+proj(H0V,k)+proj(Fr,k)
    e=np.linalg.eigvalsh(Psum)[::-1]
    print(k, np.round(e[:34],2))
```
```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
cols=[]
ks={0:20,1:3,2:3,3:45,4:3,5:4}
for a in range(6):
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    u,s,_=np.linalg.svd(OV); cols.append(u[:,:ks[a]])
C=np.linalg.qr(np.hstack(cols))[0]
Fc=W['W_fc.0']*w2
Fr=Fc-Fc@C@C.T
u,s,vt=np.linalg.svd(Fr,full_matrices=False)
Tm=vt[:32].T
pos=[]
for a in [0,3]:
    sa=slice(64*a,64*a+64)
    Q=W['W_q.0'][sa]*w0; K=W['W_k.0'][sa]*w0
    uu,ss,vv=np.linalg.svd(Q.T@K)
    print('QK sv H%d'%a, np.round(ss[:30],2))
    pos+=[uu[:,:16],vv[:16].T]
Pq=np.linalg.qr(np.hstack(pos))[0]
c=[np.linalg.norm(Pq.T@Tm[:,i]) for i in range(32)]
print('per MLP0 dir, norm in L0 QK-pos space:', np.round(c,2))
```
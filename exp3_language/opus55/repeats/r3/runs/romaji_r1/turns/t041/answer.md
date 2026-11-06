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
T=np.linalg.svd(Fr,full_matrices=False)[2][:25].T
def M(l,h):
    w=W[f'ln1_w.{l}']; s=slice(64*h,64*h+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w), W[f'W_q.{l}'][s]@W[f'ln1_b.{l}'], (W[f'W_k.{l}'][s]*w)
kdirs=[];names=[]
for l in range(4):
    for h in range(6):
        m,qb,K=M(l,h)
        B=m@T   # query(all) x key(token)
        u,s,vt=np.linalg.svd(B)
        kp=(K.T@qb)@T   # bias-driven key pref over tokens
        kdirs.append(vt[0]); names.append(f'L{l}H{h}')
        print(f'L{l}H{h} key-token block sv', np.round(s[:4],2), ' biaspref |%.2f|'%np.linalg.norm(kp/8), ' cos(top keytok, biaspref)=%.2f'%(abs(vt[0]@kp)/np.linalg.norm(kp)))
K_=np.array(kdirs)
cm=np.abs(K_@K_.T)
np.set_printoptions(linewidth=200)
print(np.round(cm[6:,6:],2))
```
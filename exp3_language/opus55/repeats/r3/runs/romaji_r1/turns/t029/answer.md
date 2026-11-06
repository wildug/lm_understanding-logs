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
OV5=W['W_o.0'][:,320:384]@(W['W_v.0'][320:384]*w0)
P=np.linalg.svd(OV5)[2][:3]   # 3 positional dims read by H5 (n-coords)
kd=[]
for h in range(6):
    s=slice(64*h,64*h+64)
    Q=W['W_q.0'][s]*w0; K=W['W_k.0'][s]*w0
    u,sv,vt=np.linalg.svd(Q.T@K)
    for i in range(2):
        print(h,i,'sv %.2f'%sv[i],' q-dir: P %.2f tok %.2f'%(np.linalg.norm(P@u[:,i])**2,np.linalg.norm(Tm.T@u[:,i])**2),'  k-dir: P %.2f tok %.2f'%(np.linalg.norm(P@vt[i])**2,np.linalg.norm(Tm.T@vt[i])**2))
    kd.append(vt[0])
kd=np.array(kd)
print(np.round(np.abs(kd@kd.T),2))
```
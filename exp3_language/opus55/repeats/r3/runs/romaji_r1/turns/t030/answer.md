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
OV3=W['W_o.0'][:,192:256]@(W['W_v.0'][192:256]*w0)
H3o=np.linalg.svd(OV3)[0][:,:25]
vecs=[];names=[]
for l in range(1,4):
    w=W[f'ln1_w.{l}']; b=W[f'ln1_b.{l}']
    for h in range(6):
        s=slice(64*h,64*h+64)
        K=W[f'W_k.{l}'][s]*w; qb=W[f'W_q.{l}'][s]@b
        Q=W[f'W_q.{l}'][s]*w; kb=W[f'W_k.{l}'][s]@b
        kp=K.T@qb/8      # key preference functional on n
        qp=Q.T@kb/8      # query-dependent constant (irrelevant for softmax) skip
        t=Tm.T@kp
        vecs.append(t); names.append(f'L{l}H{h}')
        print(f'L{l}H{h} |kp|={np.linalg.norm(kp):.2f} |kp on tok|={np.linalg.norm(t):.2f} (x sqrt(384)={np.linalg.norm(t)*19.6:.1f}) |kp on H3o|={np.linalg.norm(H3o.T@kp)*19.6:.1f}')
V=np.array(vecs); Vn=V/np.linalg.norm(V,axis=1,keepdims=True)
print(np.round(Vn@Vn.T,2)[:12,:12])
```
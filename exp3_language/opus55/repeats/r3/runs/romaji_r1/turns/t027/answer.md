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
OV0=W['W_o.0'][:,0:64]@(W['W_v.0'][0:64]*w0)
def M(l,h):
    w=W[f'ln1_w.{l}']; s=slice(64*h,64*h+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
def sc(A): return np.trace(A)/(np.linalg.norm(A)*np.sqrt(A.shape[0]))
print('blocks: q-side x k-side, cur=token, p3=via L0H3, p0=via L0H0')
for l in range(1,4):
    for h in range(6):
        m=M(l,h)
        out=[]
        for qn,qm in [('cur',np.eye(384)),('p3',OV3),('p0',OV0)]:
            for kn,km in [('cur',np.eye(384)),('p3',OV3),('p0',OV0)]:
                A=Tm.T@qm.T@m@km@Tm
                out.append(f'{qn}-{kn}:{sc(A):+.2f}')
        print(f'L{l}H{h}',' '.join(out))
```
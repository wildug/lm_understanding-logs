```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]
    return [(Q[64*j:64*j+64],K[64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
lw0=W['ln1_w.0']
A=np.where(lw0>=0.5)[0]; print('n A',len(A))
TA=np.eye(384)[:,A]
OVu=sum(W['W_o.0'][:,64*j:64*j+64]@(W['W_v.0'][64*j:64*j+64]*lw0) for j in [0,1,4,5])
U,S,Vt=np.linalg.svd(OVu); U3=U[:,:3]
# subspace of A orthogonal to U3
X=TA - U3@(U3.T@TA); Qa,_=np.linalg.qr(X); Qa=Qa[:,:len(A)-3]
rand_frac=len(A)/384
for l in [1,2,3]:
    for h in range(6):
        Q,K=HS[l][h]; M=Q.T@K
        m=Qa.T@M@Qa
        ev=np.linalg.eigvals(m); ev=ev[np.argsort(-np.abs(ev))]
        sym=(m+m.T)/2; e=np.linalg.eigvalsh(sym)
        print(f'L{l}H{h} frac AA={np.linalg.norm(m)/np.linalg.norm(M):.2f} (rand {rand_frac:.2f})  eig',' '.join(f'{abs(x):.2f}@{np.degrees(np.angle(x)):.0f}' for x in ev[:6]), f' sym+/-={e[e>0].sum()/-e[e<0].sum():.2f}')
```
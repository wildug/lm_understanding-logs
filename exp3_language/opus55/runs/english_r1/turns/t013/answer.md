```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]; V=W[f'W_v.{l}']*lw[None,:]
    O=W[f'W_o.{l}']
    return [(Q[64*j:64*j+64],K[64*j:64*j+64],V[64*j:64*j+64],O[:,64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
lw0=W['ln1_w.0']
C=np.eye(384)-np.ones((384,384))/384
OVu=sum(W['W_o.0'][:,64*j:64*j+64]@(W['W_v.0'][64*j:64*j+64]*lw0) for j in [0,1,4,5])
U,S,Vt=np.linalg.svd(C@OVu); U3=U[:,:3]
print('U3 top coords', [list(np.argsort(-np.abs(U3[:,k]))[:6]) for k in range(3)])
for l in range(1,4):
    lb=W[f'ln1_b.{l}']
    for j in range(6):
        Q,K,V,O=HS[l][j]
        Qr=W[f'W_q.{l}'][64*j:64*j+64]; Kr=W[f'W_k.{l}'][64*j:64*j+64]
        qb=Qr@lb; kb=Kr@lb
        M=Q.T@K
        e=np.linalg.eigvals(U3.T@M@U3)
        print(f'L{l}H{j} |M|={np.linalg.norm(M):.1f} |U3MU3|={np.linalg.norm(U3.T@M@U3):.2f} |M U3|={np.linalg.norm(M@U3):.2f} |U3 M|={np.linalg.norm(U3.T@M):.2f} |qb K U3|={np.linalg.norm(qb@K@U3):.2f} |qb K|={np.linalg.norm(qb@K):.2f}  |K U3|/|K|={np.linalg.norm(K@U3)/np.linalg.norm(K):.2f} |Q U3|/|Q|={np.linalg.norm(Q@U3)/np.linalg.norm(Q):.2f}',
              'eig',' '.join(f'{abs(x):.1f}@{np.degrees(np.angle(x)):.0f}' for x in e))
```
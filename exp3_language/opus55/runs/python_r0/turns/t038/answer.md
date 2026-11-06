```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
lw0=W['ln1_w.0']
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
Pc=np.eye(384)-P@P.T
_,S2,Vt2=svd(Vs@Pc); T=Vt2[:27].T
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
X5=OVh(5)@T; X1=OVh(1)@T
Er=T/lw0[:,None]
lb0=W['ln1_b.0']
M0=g('W_q.0',0).T@g('W_k.0',0)
u,s,vt=svd(P.T@M0@T); v0=vt[0]; u0=u[:,0]
kb0=T.T@(g('W_k.0',0).T@(g('W_q.0',0)@lb0))
print('L0H0: v0 vs own keybias(T) cos %.2f ; TT key dir cos %.2f'%(v0@kb0/np.linalg.norm(kb0), v0@svd(T.T@M0@T)[2][0]))
# query side: u0 in P coords; the positional vector average? use P-projection of ln1_b? print u0.(P^T lb0)
print('u0 . P^T lb0 = %.3f'%(u0@(P.T@lb0)))
for l in range(1,4):
    lw=W[f'ln1_w.{l}'];lb=W[f'ln1_b.{l}']
    for j in range(6):
        s_=slice(j*64,(j+1)*64)
        qb=W[f'W_q.{l}'][s_]@lb; K=W[f'W_k.{l}'][s_]*lw
        kp5=X5.T@K.T@qb; kpE=Er.T@K.T@qb; kp1=X1.T@K.T@qb
        c5=kp5@v0/np.linalg.norm(kp5); cE=kpE@v0/np.linalg.norm(kpE); c1=kp1@v0/np.linalg.norm(kp1)
        print(f'L{l}H{j} signed cos with v0: prev {c5:+.2f} (|{np.linalg.norm(kp5):.1f}|)  current {cE:+.2f} (|{np.linalg.norm(kpE):.1f}|)  2back {c1:+.2f}')
```
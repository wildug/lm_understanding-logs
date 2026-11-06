```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
def fold(l):
    w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}']*w, W[f'W_k.{l}']*w, W[f'W_v.{l}']*w, W[f'W_o.{l}']
F={l:fold(l) for l in range(4)}
Wq,Wk,Wv,Wo=F[0]
QK0={j:Wq[S(j)].T@Wk[S(j)] for j in range(6)}
# positional subspace estimate: top singular subspaces (both sides) of H1,H5,H2,H3 QK
def top(M,k):
    U,s,Vt=np.linalg.svd(M); return np.concatenate([U[:,:k],Vt[:k].T],1)
A=np.concatenate([top(QK0[1],10),top(QK0[5],16),top(QK0[2],4),top(QK0[3],4)],1)
U,s,_=np.linalg.svd(A); print('pos-subspace candidate sv', s[:40].round(2))
Ppos=U[:,:24]
# Note: positional info enters layer 1 via residual unchanged (x0 contains p), but LN1.1 rescales by ln1_w.1. Directions are in raw residual coordinates.
w1=W['ln1_w.1']
for l in range(1,4):
    q,k,v,o=F[l]
    for j in range(6):
        QK=q[S(j)].T@k[S(j)]
        fq=np.linalg.norm(Ppos.T@QK)**2/np.linalg.norm(QK)**2
        fk=np.linalg.norm(QK@Ppos)**2/np.linalg.norm(QK)**2
        fb=np.linalg.norm(Ppos.T@QK@Ppos)**2/np.linalg.norm(QK)**2
        ev=np.linalg.eigvals(Ppos.T@QK@Ppos); 
        print(f'L{l}H{j} frac q-side in pos {fq:.2f} k-side {fk:.2f} both {fb:.3f} (rand {24/384:.3f}/{(24/384)**2:.4f}); restricted eig top', ' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in sorted(ev,key=lambda e:-abs(e))[:6]))
```
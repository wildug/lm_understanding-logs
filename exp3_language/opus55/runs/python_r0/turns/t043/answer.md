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
Er=T/lw0[:,None]; Er=Er/np.linalg.norm(Er)*10
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
X5=OVh(5)@T; X1=OVh(1)@T
def heads(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*64,(j+1)*64)
    Q=W[f'W_q.{l}'][s]*lw; K=W[f'W_k.{l}'][s]*lw; V=W[f'W_v.{l}'][s]*lw; O=W[f'W_o.{l}'][:,s]
    return Q.T@K, O@V
QK={};OV={}
for l in range(4):
    for j in range(6): QK[l,j],OV[l,j]=heads(l,j)
def tr(M): return np.trace(M)/np.linalg.norm(M)
rng=np.random.default_rng(0)
Rs=[np.linalg.qr(rng.normal(size=(27,27)))[0] for _ in range(20)]
def z(A,M,B):
    Z=A.T@M@B; return tr(Z)/np.std([tr(Z@R) for R in Rs])
# key-side features written by L1 heads: Y_a^X = OV_{1,a} X  (token info from attended position)
print('z for (query feature E or X5) vs key feature L1Ha(E/X5/X1)')
for l in [2,3]:
    for j in range(6):
        M=QK[l,j]; row=[]
        for a in range(6):
            vals=[z(Er,M,OV[1,a]@Er), z(Er,M,OV[1,a]@X5), z(X5,M,OV[1,a]@X5), z(Er,M,OV[1,a]@X1)]
            row.append('/'.join(f'{v:4.1f}' for v in vals))
        print(f'L{l}H{j}',' '.join(row))
```
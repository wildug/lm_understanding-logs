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
Eraw=T/lw0[:,None]   # residual token dirs in T coords (not orthonormal)
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
F={'E':Eraw/np.linalg.norm(Eraw),'X5':OVh(5)@T,'X1':OVh(1)@T}
def QKB(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*64,(j+1)*64)
    return (W[f'W_q.{l}'][s]*lw).T@(W[f'W_k.{l}'][s]*lw)
def tr(M): return np.trace(M)/np.linalg.norm(M)
rng=np.random.default_rng(0)
Rs=[np.linalg.qr(rng.normal(size=(27,27)))[0] for _ in range(20)]
combos=[('E','E','0'),('X5','E','1'),('X1','E','2'),('X1','X5','1'),('X5','X5','0'),('X1','X1','0'),('E','X5','ind'),('X5','X1','ind'),('E','X1','-2')]
print('z-scores (trace ratio / null sd):  '+'  '.join(f'{a}-{b}[{d}]' for a,b,d in combos))
for l in range(1,4):
    for j in range(6):
        M=QKB(l,j); row=[]
        for a,b,d in combos:
            Z=F[a].T@M@F[b]; v=tr(Z); nl=np.std([tr(Z@R) for R in Rs])
            row.append(f'{v/nl:6.1f}')
        print(f'L{l}H{j}',' '.join(row))
```
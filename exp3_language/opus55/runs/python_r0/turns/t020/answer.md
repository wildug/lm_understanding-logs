```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
Pc=np.eye(384)-P@P.T
_,S2,Vt2=svd(Vs@Pc); T=Vt2[:27].T
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)   # h-space in -> residual out
X={a:OVh(a)@T for a in [1,5,2,3]}
def QKB(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*64,(j+1)*64)
    return (W[f'W_q.{l}'][s]*lw).T@(W[f'W_k.{l}'][s]*lw)
def tr(M): return np.trace(M)/np.linalg.norm(M)
rng=np.random.default_rng(0)
Rs=[np.linalg.qr(rng.normal(size=(27,27)))[0] for _ in range(50)]
pairs=[(5,5),(1,1),(5,1),(1,5),(2,2),(3,3)]
print('tr(X_qside^T QK_B X_kside)/norm  for (q-source,k-source); null sd from random rotation in parentheses')
for l in range(1,4):
    for j in range(6):
        M=QKB(l,j); row=[]
        for (a,b) in pairs:
            Z=X[a].T@M@X[b]; v=tr(Z); nl=np.std([tr(Z@R) for R in Rs[:20]])
            row.append(f'{a}{b}:{v:5.2f}({nl:.2f})')
        print(f'L{l}H{j}',' '.join(row))
```
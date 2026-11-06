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
E=np.linalg.qr(T/lw0[:,None])[0]
for j in range(6):
    M=T.T@g('W_q.0',j).T@g('W_k.0',j)@T
    ev=np.linalg.eigvalsh((M+M.T)/2)
    print(f'L0H{j} TT sym eig (h-space):',np.round(ev[:6],2),'...',np.round(ev[-6:],2))
def QKB(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*64,(j+1)*64)
    return (W[f'W_q.{l}'][s]*lw).T@(W[f'W_k.{l}'][s]*lw)
for l in range(1,4):
    for j in range(6):
        M=E.T@QKB(l,j)@E; ev=np.linalg.eigvalsh((M+M.T)/2)
        print(f'L{l}H{j} EE sym eig:',np.round(ev[:6],2),'...',np.round(ev[-5:],2), ' antisym/sym %.2f'%(np.linalg.norm(M-M.T)/np.linalg.norm(M+M.T)))
```
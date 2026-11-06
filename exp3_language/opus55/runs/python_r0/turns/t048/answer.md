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
Er=T/lw0[:,None]
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
X5=OVh(5)@T
tau={}
for j in [0,2,3]:
    M=g('W_q.0',j).T@g('W_k.0',j); tau[j]=svd(P.T@M@T)[2][0]
KE={};K5={}
for l in range(1,4):
    lw=W[f'ln1_w.{l}'];lb=W[f'ln1_b.{l}']
    for j in range(6):
        s_=slice(j*64,(j+1)*64)
        qb=W[f'W_q.{l}'][s_]@lb; K=W[f'W_k.{l}'][s_]*lw
        KE[(l,j)]=Er.T@K.T@qb; K5[(l,j)]=X5.T@K.T@qb
keys=list(KE)
A=np.array([KE[k]/np.linalg.norm(KE[k]) for k in keys])
print('signed cos among current-token key preferences (rows/cols L1H0..L3H5):')
np.set_printoptions(linewidth=200)
print(np.round(A@A.T,2))
print('cos with tau0, tau2, tau3:')
for k in keys: print(k, ' '.join(f'{KE[k]@tau[t]/np.linalg.norm(KE[k]):+.2f}' for t in [0,2,3]))
# top common direction
u,s,vt=svd(A); print('sv of stacked normalized prefs',np.round(s[:6],2)); c=vt[0]
print('common dir cos with taus',[round(float(c@tau[t]),2) for t in [0,2,3]])
```
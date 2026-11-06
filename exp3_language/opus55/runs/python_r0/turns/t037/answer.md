```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
Pc=np.eye(384)-P@P.T
_,S2,Vt2=svd(Vs@Pc); T=Vt2[:27].T
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
X5=OVh(5)@T; X1=OVh(1)@T
tau={}
for j in [0,2,3]:
    M=g('W_q.0',j).T@g('W_k.0',j); tau[j]=svd(P.T@M@T)[2][0]
prefs={}
for l in range(1,4):
    lw=W[f'ln1_w.{l}'];lb=W[f'ln1_b.{l}']
    for j in range(6):
        s=slice(j*64,(j+1)*64)
        qb=W[f'W_q.{l}'][s]@lb; K=W[f'W_k.{l}'][s]*lw
        kp5=X5.T@K.T@qb; kp1=X1.T@K.T@qb
        # null: typical magnitude of a random 27-dim functional through same K: use rotations of X5 columns
        prefs[(l,j)]=(kp5,kp1)
        cos=lambda a,b: abs(a@b)/np.linalg.norm(a)/np.linalg.norm(b)
        print(f'L{l}H{j} |pref prev|={np.linalg.norm(kp5):6.2f} |pref 2back|={np.linalg.norm(kp1):6.2f}  cos(prev,tau0/2/3)=',' '.join(f'{cos(kp5,tau[t]):.2f}' for t in [0,2,3]),' cos(2back,tau)=',' '.join(f'{cos(kp1,tau[t]):.2f}' for t in [0,2,3]), ' cos(prev,2back) %.2f'%cos(kp5,kp1))
keys=list(prefs.keys())
Pm=np.array([prefs[k][0]/np.linalg.norm(prefs[k][0]) for k in keys])
print('pairwise |cos| among prev-token key preferences (L1..L3 heads):')
print(np.round(np.abs(Pm@Pm.T),2))
```
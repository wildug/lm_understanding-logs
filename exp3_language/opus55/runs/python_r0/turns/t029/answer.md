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
on=sum(np.linalg.norm(W[f'W_o.{l}'],axis=1)**2+np.linalg.norm(W[f'W_proj.{l}'],axis=1)**2 for l in range(4))
mass=np.argsort(-on)[:12]
Ea=T/lw0[:,None]; Eb=T/np.maximum(lw0,0.1)[:,None]; Ec=Ea.copy(); Ec[mass]=0
print('frac of Ea norm in massive dims %.3f'%(np.linalg.norm(Ea[mass])/np.linalg.norm(Ea)))
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
X5=OVh(5)@T; X1=OVh(1)@T
def QKB(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*64,(j+1)*64)
    return (W[f'W_q.{l}'][s]*lw).T@(W[f'W_k.{l}'][s]*lw)
def tr(M): return np.trace(M)/np.linalg.norm(M)
rng=np.random.default_rng(0)
Rs=[np.linalg.qr(rng.normal(size=(27,27)))[0] for _ in range(20)]
def z(A,M,B):
    Z=A.T@M@B; return tr(Z)/np.std([tr(Z@R) for R in Rs])
print('E-E, X5-E, E-X5 for variants a,b,c')
for l in range(1,4):
    for j in range(6):
        M=QKB(l,j)
        print(f'L{l}H{j}',' | '.join(' '.join(f'{z(A,M,B):6.1f}' for A,B in [(E,E),(X5,E),(E,X5)]) for E in [Ea,Eb,Ec]))
```
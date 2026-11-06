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
Pr=np.linalg.qr(P/lw0[:,None])[0]
def H(l,j):
    lw=W[f'ln1_w.{l}'];lb=W[f'ln1_b.{l}'];s=slice(j*64,(j+1)*64)
    Q=W[f'W_q.{l}'][s]*lw; K=W[f'W_k.{l}'][s]*lw; V=W[f'W_v.{l}'][s]*lw; O=W[f'W_o.{l}'][:,s]
    return Q,K,V,O,W[f'W_q.{l}'][s]@lb
OVsub={}
for j in range(6):
    Q,K,V,O,_=H(0,j); U,S,_=svd(O@V); r=int((S>0.15*S[0]).sum()); OVsub[j]=U[:,:min(r,30)]
on=sum(np.linalg.norm(W[f'W_o.{l}'],axis=1)**2+np.linalg.norm(W[f'W_proj.{l}'],axis=1)**2 for l in range(4))
mass=np.argsort(-on)[:8]
for l in range(1,4):
  for j in range(6):
    Q,K,V,O,qb=H(l,j)
    kb=K.T@qb; n=np.linalg.norm(kb)
    fr=lambda B: np.linalg.norm(B.T@kb)/n
    print(f'L{l}H{j} keybias {n:.1f}: E {fr(E):.2f} Pos {fr(Pr):.2f} ',' '.join(f'OV0{a}({OVsub[a].shape[1]}) {fr(OVsub[a]):.2f}' for a in range(6)),' massdims %.2f'%(np.linalg.norm(kb[mass])/n))
```
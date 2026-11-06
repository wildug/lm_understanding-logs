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
E=np.linalg.qr(T/lw0[:,None])[0]   # residual-space token subspace (approx)
Pr=np.linalg.qr(P/lw0[:,None])[0]
np.save('/tmp/E.npy',E); np.save('/tmp/Pr.npy',Pr)
def heads(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*64,(j+1)*64)
    Q=W[f'W_q.{l}'][s]*lw; K=W[f'W_k.{l}'][s]*lw; V=W[f'W_v.{l}'][s]*lw; O=W[f'W_o.{l}'][:,s]
    return Q.T@K, O@V
QK={};OV={}
for l in range(4):
    for j in range(6): QK[l,j],OV[l,j]=heads(l,j)
def tr(M): return np.trace(M)/np.linalg.norm(M)
print('self token match tr(E^T QK E)/n:')
for l in range(1,4): print(l,[round(tr(E.T@QK[l,j]@E),2) for j in range(6)])
for A in [(0,1),(0,5),(0,0),(0,2),(0,3),(0,4)]:
    print('A=L%dH%d'%A,'induction tr(E^T QK_B OV_A E)/n per B:')
    for l in range(1,4):
        print('  ',l,[round(tr(E.T@QK[l,j]@OV[A]@E),2) for j in range(6)], ' rel size',[round(np.linalg.norm(E.T@QK[l,j]@OV[A]@E)/np.linalg.norm(QK[l,j])/np.linalg.norm(OV[A]@E),3) for j in range(6)])
```
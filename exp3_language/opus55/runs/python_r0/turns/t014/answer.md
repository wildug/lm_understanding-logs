```python
import numpy as np
E=np.load('/tmp/E.npy')
def heads(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*64,(j+1)*64)
    Q=W[f'W_q.{l}'][s]*lw; K=W[f'W_k.{l}'][s]*lw; V=W[f'W_v.{l}'][s]*lw; O=W[f'W_o.{l}'][:,s]
    return Q.T@K, O@V
QK={};OV={}
for l in range(4):
    for j in range(6): QK[l,j],OV[l,j]=heads(l,j)
def tr(M): return np.trace(M)/np.linalg.norm(M)
for A in [(0,1),(0,5)]:
    M=E.T@OV[A]@E
    out=OV[A]@E; Uo=np.linalg.qr(out)[0]
    print(A,'tr(E^T OV E)/n',round(tr(M),2),'cos angles out-subspace vs E',np.round(np.linalg.svd(Uo.T@E,compute_uv=False)[:6],2))
rng=np.random.default_rng(1)
null=[]
for t in range(200):
    R=np.linalg.qr(rng.normal(size=(384,27)))[0]
    l=rng.integers(1,4);j=rng.integers(0,6);A=[(0,1),(0,5)][rng.integers(0,2)]
    null.append(tr(R.T@QK[l,j]@OV[A]@R))
null=np.array(null);print('null random subspace: mean %.2f sd %.2f max %.2f'%(null.mean(),null.std(),np.abs(null).max()))
# also null with E on query side but random subspace through OV on key side
null2=[]
for t in range(200):
    R=np.linalg.qr(rng.normal(size=(384,27)))[0]
    l=rng.integers(1,4);j=rng.integers(0,6)
    null2.append(tr(E.T@QK[l,j]@OV[0,5]@R))
null2=np.array(null2);print('null2: mean %.2f sd %.2f'%(null2.mean(),null2.std()))
```
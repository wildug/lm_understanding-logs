```python
import numpy as np
hd=64
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
w1=W['ln1_w.0']
OV1=hm(0,1)[3]@hm(0,1)[2]; OV5=hm(0,5)[3]@hm(0,5)[2]
_,_,Vt=np.linalg.svd(np.concatenate([OV1/np.linalg.norm(OV1),OV5/np.linalg.norm(OV5)],0)); T=Vt[:21]
dT=(T**2).sum(0)  # per-coordinate energy in T
# positional: column energy of Wq,Wk of H1,H5 (in z coords)
pos=sum((hm(0,j)[i]**2).sum(0)/np.linalg.norm(hm(0,j)[i])**2 for j in [1,5] for i in [0,1])
vv=sum((hm(0,j)[2]**2).sum(0)/np.linalg.norm(hm(0,j)[2])**2 for j in [1,5])
a4=((hm(0,4)[2])**2).sum(0)/np.linalg.norm(hm(0,4)[2])**2
print('corr dT,w1',np.corrcoef(dT,w1)[0,1],' corr pos,w1',np.corrcoef(pos,w1)[0,1],' corr dT,pos',np.corrcoef(dT,pos)[0,1], 'corr a4,w1',np.corrcoef(a4,w1)[0,1])
o=np.argsort(-w1)
np.set_printoptions(linewidth=200, precision=2, suppress=True)
print('w1 sorted', w1[o][:40])
print('dT     ', (dT/dT.mean())[o][:40])
print('pos    ', (pos/pos.mean())[o][:40])
print('vv     ', (vv/vv.mean())[o][:40])
print('a4     ', (a4/a4.mean())[o][:40])
# Gini/participation of coordinates
def pr(x): return x.sum()**2/(x**2).sum()
print('participation ratio dT %.1f pos %.1f vv %.1f a4 %.1f'%(pr(dT),pr(pos),pr(vv),pr(a4)))
```
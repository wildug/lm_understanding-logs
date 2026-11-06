```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def topdir(M): return np.linalg.svd(M)[2][0]
k1=topdir(head(0,1)[1]); k2=topdir(head(0,2)[1]); k4=topdir(head(0,4)[1]); k5=topdir(head(0,5)[1])
q1=topdir(head(0,1)[0]); q5=topdir(head(0,5)[0]); v5=topdir(head(0,5)[2]); v1=topdir(head(0,1)[2])
# MLP0 reads with ln2 gain (the input to MLP0 is LN2(x)); embedding enters LN2 too. Use W_fc.0*ln2_w.0
Fc=W['W_fc.0']*W['ln2_w.0']
rng=np.random.default_rng(0)
R=rng.normal(size=(384,2000)); R/=np.linalg.norm(R,axis=0)
base=np.linalg.norm(Fc@R,axis=0)
print("MLP0 response norm to random unit dirs: mean %.2f sd %.2f max %.2f"%(base.mean(),base.std(),base.max()))
for nm,v in [('k1',k1),('k2',k2),('k4',k4),('k5',k5),('q1',q1),('q5',q5),('v5',v5),('v1',v1)]:
    print(nm, "MLP0 resp %.2f"%np.linalg.norm(Fc@v), " L0H3 Wv resp %.2f"%np.linalg.norm(head(0,3)[2]@v), " L0H3 Wq %.2f Wk %.2f"%(np.linalg.norm(head(0,3)[0]@v),np.linalg.norm(head(0,3)[1]@v)),
          " L0H0 q/k/v %.2f %.2f %.2f"%tuple(np.linalg.norm(m@v) for m in head(0,0)[:3]))
b3=np.linalg.norm(head(0,3)[2]@R,axis=0); print("L0H3 Wv random dir: mean %.2f max %.2f"%(b3.mean(),b3.max()))
# per-coordinate: is k1 concentrated on few residual coordinates?
for nm,v in [('k1',k1),('k5',k5),('q1',q1),('v5',v5)]:
    a=np.abs(v); o=np.argsort(-a)[:8]
    print(nm,"top coords",o,a[o].round(2),"participation",(1/np.sum(v**4)).round(1))
```
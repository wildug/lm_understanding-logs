```python
import numpy as np
hd=64
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
_,_,Vt=np.linalg.svd(hm(0,1)[3]@hm(0,1)[2]); T1=Vt[:22]
_,_,Vt=np.linalg.svd(hm(0,5)[3]@hm(0,5)[2]); T5=Vt[:22]
_,_,Vt=np.linalg.svd(np.concatenate([T1,T5],0)); T=Vt[:22]
PT=T.T@T; PN=np.eye(384)-PT
for j in range(6):
    Wq,Wk,Wv,Wo=hm(0,j); QK=Wq.T@Wk/8
    tot=np.linalg.norm(QK)**2
    parts=[np.linalg.norm(A@QK@B)**2/tot for A,B in [(PT,PT),(PT,PN),(PN,PT),(PN,PN)]]
    vparts=[np.linalg.norm(Wv@P)**2/np.linalg.norm(Wv)**2 for P in [PT,PN]]
    print(f'L0H{j} QK frac TT %.2f TN %.2f NT %.2f NN %.2f | Wv frac T %.2f N %.2f'%(*parts,*vparts))
# MLP0
Wf=W['W_fc.0']*W['ln2_w.0']
print('W_fc.0 in T frac', np.linalg.norm(Wf@PT)**2/np.linalg.norm(Wf)**2)
```
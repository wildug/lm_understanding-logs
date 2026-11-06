```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
lw0=W['ln1_w.0']
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
Pc=np.eye(384)-P@P.T
_,S2,Vt2=svd(Vs@Pc); T=Vt2[:40].T
print('V(1,5) sv after P removal',np.round(S2[:40],2))
Eraw=T/lw0[:,None]   # residual-space directions (not orthonormal)
E=np.linalg.qr(Eraw)[0]
E27=E[:,:27]
for nm,M in [('W_fc.0',W['W_fc.0']*W['ln2_w.0']),('W_v.0 heads0,2,3,4',np.vstack([g('W_v.0',j) for j in [0,2,3,4]])*lw0),('W_q.0 all',W['W_q.0']*lw0),('W_k.0 all',W['W_k.0']*lw0),('W_fc.1',W['W_fc.1']*W['ln2_w.1']),('W_q.1',W['W_q.1']*W['ln1_w.1']),('W_v.1',W['W_v.1']*W['ln1_w.1'])]:
    s=np.linalg.svd(M@E,compute_uv=False)
    print(nm,np.round(s[:34],2))
```
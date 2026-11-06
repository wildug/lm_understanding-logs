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
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
X5=OVh(5)@T; X1=OVh(1)@T
print('X5 sv',np.round(np.linalg.svd(X5,compute_uv=False),2))
print('X1 sv',np.round(np.linalg.svd(X1,compute_uv=False),2))
Wf=W['W_fc.0']*W['ln2_w.0']
print('MLP0 reading prev tok (Wf X5) sv',np.round(np.linalg.svd(Wf@X5,compute_uv=False),1))
print('MLP0 reading 2back (Wf X1) sv',np.round(np.linalg.svd(Wf@X1,compute_uv=False),1))
for (l,j) in [(2,1),(3,1),(3,5),(2,2)]:
    lw=W[f'ln1_w.{l}'];s=slice(j*64,(j+1)*64)
    K=W[f'W_k.{l}'][s]*lw
    print(f'L{l}H{j} K reading X5 sv',np.round(np.linalg.svd(K@X5,compute_uv=False),2))
Wf1=W['W_fc.1']*W['ln2_w.1']
print('MLP1 reading X5 sv',np.round(np.linalg.svd(Wf1@X5,compute_uv=False),1))
```
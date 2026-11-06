```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
A=np.concatenate([W['W_v.0'][S(1)],W['W_v.0'][S(5)]],0)
U,s,Vt=np.linalg.svd(A); T=Vt[:27].T
def fold(l):
    w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}']*w, W[f'W_k.{l}']*w, W[f'W_v.{l}']*w, W[f'W_o.{l}']
F={l:fold(l) for l in range(4)}
for l in range(4):
    q,k,v,o=F[l]
    for j in range(6):
        QK=q[S(j)].T@k[S(j)]
        M=T.T@QK@T
        sm=np.linalg.svd(M,compute_uv=False)
        sk=np.linalg.svd(k[S(j)]@T,compute_uv=False); sq=np.linalg.svd(q[S(j)]@T,compute_uv=False)
        print(f'L{l}H{j} T^T QK T sv {sm[:5]} | kT sv {sk[:5]} | qT sv {sq[:5]}')
```
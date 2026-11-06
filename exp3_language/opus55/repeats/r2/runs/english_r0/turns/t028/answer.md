```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
def orth(X): return np.linalg.qr(X)[0]
q,k,v,o = head_mats(0,2)
OV=o@v
M02=q.T@k/8
# positional subspace from QK top right/left singular spaces
Uq,sq,Vq=np.linalg.svd(M02)
for npos in [0,16,24,32]:
    P = orth(np.concatenate([Uq[:,:npos],Vq[:npos].T],1)) if npos>0 else np.zeros((384,0))
    Pi = np.eye(384)-P@P.T
    sv=np.linalg.svd(OV@Pi,compute_uv=False)
    print(npos, P.shape[1], sv[:40].round(3))
    r = sv[:-1]/sv[1:]
    print('   ratios', r[:38].round(2))
```
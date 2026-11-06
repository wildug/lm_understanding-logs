```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
OV=head(3,3)[3]@head(3,3)[2]
Uo=np.linalg.svd(W['W_proj.3'])[0]
Vo=np.linalg.svd(OV)[0]
for rU in [22,24,26,28,30,34]:
    for rO in [30,40]:
        c=np.linalg.svd(Uo[:,:rU].T@Vo[:,:rO],compute_uv=False)
        print(f"rU {rU} rO {rO}: #cos>0.4 {np.sum(c>0.4)}  #cos>0.3 {np.sum(c>0.3)}  last 8:",c[-8:] if rU<=rO else c[-8:])
```
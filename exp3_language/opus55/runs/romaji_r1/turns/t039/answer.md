```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
Wv3=head(0,3)[2]; Wv0=head(0,0)[2]
T=rowsp(np.vstack([Wv3,Wv0]),32)
Wq,Wk,Wv,Wo=head(3,3); OV=Wo@Wv
for rU in [26,30,36]:
    U=colsp(W['W_proj.3'],rU)
    print(f"U {rU}: sv of U^T OV33 T:",np.linalg.svd(U.T@OV@T,compute_uv=False))
print("OV33 T (no U):",np.linalg.svd(OV@T,compute_uv=False))
# direct path proxy: MLP3 / W_proj.3 output vs token input: does any linear map exist? skip
```
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
Uo,So,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
OV=head(3,3)[3]@head(3,3)[2]
for r in [24,28,32]:
    U=Uo[:,:r]
    print(r,"sv of U^T OV33:",np.linalg.svd(U.T@OV,compute_uv=False))
# per output direction k: how much does OV33 write there (norm of row of U^T OV), along with So
R=Uo[:,:34].T@OV
print("per W_proj.3 sing-dir: So and |U_k^T OV33|")
for k in range(34): print(k, round(float(So[k]),2), round(float(np.linalg.norm(R[k])),2))
```
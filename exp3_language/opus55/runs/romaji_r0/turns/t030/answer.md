```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
w0=W['ln1_w.0']
A=np.vstack([W['W_q.0']*w0,W['W_k.0']*w0,W['W_v.0']*w0,W['W_fc.0']*W['ln2_w.0']])
_,sA,vA=np.linalg.svd(A,full_matrices=False)
Pin=vA[:100].T
U,s,_=np.linalg.svd(W['W_proj.3'])
for k0 in [28,32,40]:
    Lc=U[:,k0:]   # complement
    for j in range(6):
        M=Lc.T@OVl(3,j)@Pin
        print(f'complement(from {k0}) L3H{j}:', np.linalg.svd(M,compute_uv=False)[:12])
# W_o.3 head-3 columns: singular values and overlap with clean logit dirs
Wo=W['W_o.3'][:,192:256]
uo,so,_=np.linalg.svd(Wo)
print('W_o.3 head3 sv', so[:40])
```
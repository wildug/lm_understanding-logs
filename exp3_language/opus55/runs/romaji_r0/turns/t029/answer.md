```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
w0=W['ln1_w.0']
A=np.vstack([W['W_q.0']*w0,W['W_k.0']*w0,W['W_v.0']*w0,W['W_fc.0']*W['ln2_w.0']])
_,sA,vA=np.linalg.svd(A,full_matrices=False)
U,s,_=np.linalg.svd(W['W_proj.3'])
for npin in [60,100,150]:
    Pin=vA[:npin].T
    for (l,j) in [(3,3),(3,4)]:
        for nl in [24,31,40]:
            L=U[:,1:1+nl]
            M=L.T@OVl(l,j)@Pin
            print(f'Pin{npin} L{l}H{j} L{nl}:', np.linalg.svd(M,compute_uv=False)[:32])
# Also full OV of L3H3 restricted to Pin (no L projection)
Pin=vA[:100].T
print('L3H3 OV@Pin', np.linalg.svd(OVl(3,3)@Pin,compute_uv=False)[:36])
print('L3H3 V@Pin (64-dim value)', np.linalg.svd((W['W_v.3'][192:256]*W['ln1_w.3'])@Pin,compute_uv=False)[:36])
```
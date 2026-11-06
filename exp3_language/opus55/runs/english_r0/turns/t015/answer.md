```python
import numpy as np
hd=64
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def QK(l,h):
    s=slice(h*hd,(h+1)*hd); w=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
O2=OV(0,2)
M=QK(3,1)@O2
print('A31 O2 sv',np.round(np.linalg.svd(M,compute_uv=False)[:45],3))
print('O2 sv',np.round(np.linalg.svd(O2,compute_uv=False)[:45],3))
# symmetric part eigen
S=(M+M.T)/2
e=np.sort(np.linalg.eigvalsh(S))[::-1]
print('sym part eig top',np.round(e[:40],3)); print('bottom',np.round(e[-10:],3))
```
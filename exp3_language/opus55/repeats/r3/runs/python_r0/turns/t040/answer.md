```python
import numpy as np
hd=64
np.set_printoptions(linewidth=220, precision=2, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
Up,Sp,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
for k in [30,40]:
    U=Up[:,:k]
    A=np.concatenate([U.T@(hm(3,5)[3]@hm(3,5)[2]), U.T@(hm(3,1)[3]@hm(3,1)[2]), U.T@(hm(3,0)[3]@hm(3,0)[2])],0)
    s=np.linalg.svd(A,compute_uv=False)
    print(k,'input-side stacked copy', s[:40]); print('  ratios', s[1:40]/s[:39])
# input sides of copy heads: principal angles between L3H5 and L3H1 value input spaces (top-k)
def rsv(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k]
U=Up[:,:30]
for k in [20,24,28,32]:
    a=rsv(U.T@(hm(3,5)[3]@hm(3,5)[2]),k); b=rsv(U.T@(hm(3,1)[3]@hm(3,1)[2]),k)
    print(k, np.linalg.svd(a@b.T,compute_uv=False))
```
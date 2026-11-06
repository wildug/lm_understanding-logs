```python
import numpy as np
hd=64
w1=W['ln1_w.0']
def OV0(j):
    s=slice(j*hd,(j+1)*hd)
    return W['W_o.0'][:,s]@(W['W_v.0'][s]*w1)
def rs(M,k):
    U,S,Vt=np.linalg.svd(M); return Vt[:k]
np.set_printoptions(linewidth=200, precision=3, suppress=True)
for k in [15,20,23,26,30]:
    A=rs(OV0(1),k); B=rs(OV0(5),k)
    c=np.linalg.svd(A@B.T,compute_uv=False)
    print(k, c)
```
```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
def rowspace(M,k):
    u,s,vt=np.linalg.svd(M,full_matrices=False); return vt[:k].T, s
V3=W['W_v.0'][192:256]*w0     # reads residual dir via w0 (h=w0*n): residual reading direction = rows of V3
A,sA=rowspace(V3,40)
Fc=W['W_fc.0']*w2
for k in [30,60,100]:
    B,sB=rowspace(Fc,k)
    c=np.linalg.svd(A.T@B,compute_uv=False)
    print(k, np.round(c[:40],2))
print('V3 sv', np.round(sA[:45],2))
```
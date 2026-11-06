```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
U=colsp(W['W_proj.3'],32)
g=W['ln1_w.3']
for j in range(6):
    OV=W['W_o.3'][:,j*hd:(j+1)*hd]@(W['W_v.3'][j*hd:(j+1)*hd]*g)
    c=np.linalg.svd(U.T@colsp(OV,32),compute_uv=False)
    print(f"L3H{j} OV out (32) vs W_proj.3 out (32):",c)
rng=np.random.default_rng(0)
A=np.linalg.qr(rng.normal(size=(384,32)))[0]; B=np.linalg.qr(rng.normal(size=(384,32)))[0]
print("random:",np.linalg.svd(A.T@B,compute_uv=False)[:5])
U2=colsp(W['W_proj.2'],40)
print("W_proj.2 (40) vs W_proj.3(32):",np.linalg.svd(U.T@U2,compute_uv=False))
```
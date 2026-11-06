```python
import numpy as np, sys
np.set_printoptions(precision=2, suppress=True, linewidth=250, threshold=100000)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
q3,k3,v3,o3=H(0,3); OV3=o3@v3
T=np.linalg.svd(OV3)[2][:18].T
vecs={}
for l in range(1,4):
    b=W[f'ln1_b.{l}']
    for j in range(6):
        s_=slice(j*hd,(j+1)*hd); q,k,v,o=H(l,j)
        r=k.T@(W[f'W_q.{l}'][s_]@b)
        vecs[f"r{l}{j}"]=T.T@r
b=W['ln1_b.0']
for j in [0,3]:
    s_=slice(j*hd,(j+1)*hd); q,k,v,o=H(0,j); vecs[f"r0{j}"]=T.T@(k.T@(W['W_q.0'][s_]@b))
for j in [1,2,4,5]:
    q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(q.T@k); vecs[f"kd0{j}"]=T.T@vt[0]
names=list(vecs)
X=np.stack([vecs[n]/np.linalg.norm(vecs[n]) for n in names])
print(names)
print(X@X.T)
```
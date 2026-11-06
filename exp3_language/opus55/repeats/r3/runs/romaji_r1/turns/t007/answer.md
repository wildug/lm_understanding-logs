```python
import numpy as np
w0=W['ln1_w.0']
U=[];Vv=[]
for h in range(6):
    s=slice(64*h,64*h+64)
    OV=W['W_o.0'][:,s]@(W['W_v.0'][s]*w0)
    u,sv,vt=np.linalg.svd(OV)
    U.append(u[:,:3]);Vv.append(vt[:3])
    print(h, np.round(sv[:8],2))
print('output dir cos (top1) between heads')
print(np.round(np.abs(np.array([[U[a][:,0]@U[b][:,0] for b in range(6)] for a in range(6)])),2))
print('input dir cos (top1)')
print(np.round(np.abs(np.array([[Vv[a][0]@Vv[b][0] for b in range(6)] for a in range(6)])),2))
print('input dir cos (2nd)')
print(np.round(np.abs(np.array([[Vv[a][1]@Vv[b][1] for b in range(6)] for a in range(6)])),2))
# subspace overlap of top-2 output
def ov(A,B): return np.linalg.norm(A.T@B)**2/min(A.shape[1],B.shape[1])
print('top2 out subspace overlap'); print(np.round(np.array([[ov(U[a][:,:2],U[b][:,:2]) for b in range(6)] for a in range(6)]),2))
print('top2 in subspace overlap'); print(np.round(np.array([[ov(Vv[a][:2].T,Vv[b][:2].T) for b in range(6)] for a in range(6)]),2))
```
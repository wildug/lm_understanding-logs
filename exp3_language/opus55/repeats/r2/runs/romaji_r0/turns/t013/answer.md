```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
Up,Sp,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
Uo,So,_=np.linalg.svd(W['W_o.3'],full_matrices=False)
Up2,Sp2,_=np.linalg.svd(W['W_proj.2'],full_matrices=False)
for k in [20,22,24,26,28,30,34]:
    c=np.linalg.svd(Up[:,:k].T@Uo[:,:k],compute_uv=False)
    c2=np.linalg.svd(Up[:,:k].T@Up2[:,:k],compute_uv=False)
    print(k,'proj3 vs o3',c.round(2)[-8:],' proj3 vs proj2',c2.round(2)[-8:])
# how much of each layer-3 head OV output lies in top-k of W_proj.3
H=6;hd=64
for k in [21,24,26,28]:
    U=Up[:,:k]
    r=[]
    for j in range(H):
        s=slice(j*hd,(j+1)*hd); OV=W['W_o.3'][:,s]@(W['W_v.3'][s]*W['ln1_w.3'])
        r.append(np.linalg.norm(U.T@OV)**2/np.linalg.norm(OV)**2)
    print('k',k,'frac OV L3 heads in proj3 top-k', np.round(r,2), ' random expect', round(k/384,2))
# spectrum of L3 heads OV projected into top-28 of proj3
for j in range(H):
    s=slice(j*hd,(j+1)*hd); OV=W['W_o.3'][:,s]@(W['W_v.3'][s]*W['ln1_w.3'])
    print(f'L3H{j}', np.linalg.svd(Up[:,:30].T@OV,compute_uv=False)[:30].round(2))
```
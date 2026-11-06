```python
import numpy as np
lw0=W['ln1_w.0']; l2=W['ln2_w.0']
V2=W['W_v.0'][128:192]*lw0
FC=W['W_fc.0']*l2
V3=W['W_v.0'][192:256]*lw0
def topv(M,k): return np.linalg.svd(M)[2][:k].T
for k in [10,20,30,40,60]:
    a=np.linalg.svd(topv(V2,k).T@topv(FC,k),compute_uv=False)
    print(k,'V2 vs FC0 cosines',np.round(a,2))
# also MLP0 output vs others; check FC0 vs V of L0H3
for k in [20,30]:
    a=np.linalg.svd(topv(V3,k).T@topv(FC,60),compute_uv=False); print('V3 vs FC',k,np.round(a,2))
    a=np.linalg.svd(topv(V2,k).T@topv(V3,k),compute_uv=False); print('V2 vs V3',k,np.round(a,2))
```
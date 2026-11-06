```python
import numpy as np
Up,sp,_=np.linalg.svd(W['W_proj.3'])
w=W['ln1_w.3']
np.set_printoptions(linewidth=250,precision=1,suppress=True)
rows=[]
for h in range(6):
    s=slice(64*h,64*h+64)
    OV=W['W_o.3'][:,s]@(W['W_v.3'][s]*w)
    rows.append([np.linalg.norm(Up[:,i]@OV)/np.linalg.norm(OV)*np.sqrt(384) for i in range(36)])
P2=W['W_proj.2']; rows.append([np.linalg.norm(Up[:,i]@P2)/np.linalg.norm(P2)*np.sqrt(384) for i in range(36)])
O2=W['W_o.2']; rows.append([np.linalg.norm(Up[:,i]@O2)/np.linalg.norm(O2)*np.sqrt(384) for i in range(36)])
names=['L3H0','L3H1','L3H2','L3H3','L3H4','L3H5','MLP2','L2attn']
print('dim   ', np.arange(1,37))
print('sv    ', np.round(sp[:36],1))
for n,r in zip(names,rows): print(f'{n:6s}', np.round(r,1))
```
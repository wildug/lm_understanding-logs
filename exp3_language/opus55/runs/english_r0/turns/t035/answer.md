```python
import numpy as np
hd=64
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
Up,Sp,_=np.linalg.svd(W['W_proj.3'])
L=Up[:,:30]
for nm,M in [('proj2',W['W_proj.2'])]+[(f'OV3{h}',OV(3,h)) for h in range(6)]+[(f'OV2{h}',OV(2,h)) for h in range(6)]:
    s=np.linalg.svd(L.T@M,compute_uv=False)
    tot=np.linalg.norm(M)**2; inL=np.linalg.norm(L.T@M)**2
    print(nm,'fracL',round(float(inL/tot),3),np.round(s[:30]/s[0],2))
```
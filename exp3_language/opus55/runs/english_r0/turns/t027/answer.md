```python
import numpy as np
hd=64
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
Up,Sp,_=np.linalg.svd(W['W_proj.3'])
Uo,So,Vo=np.linalg.svd(OV(3,1))
def pc(A,B): return np.round(np.linalg.svd(A.T@B,compute_uv=False),2)
print('proj3 top23 vs L31 top24 out',pc(Up[:,:23],Uo[:,:24]))
print('proj3 24-28 vs L31 25-29',pc(Up[:,23:28],Uo[:,24:29]))
print('proj3 top28 vs L31 25-29',pc(Up[:,:28],Uo[:,24:29]))
print('proj3 top30 vs L31 top29',pc(Up[:,:30],Uo[:,:29]))
print('proj3 top30 vs L31 30-40',pc(Up[:,:30],Uo[:,29:40]))
# L3H5 out
U5,S5,_=np.linalg.svd(OV(3,5))
print('proj3 top30 vs L35 top20',pc(Up[:,:30],U5[:,:20]))
```
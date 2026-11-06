```python
import numpy as np
hd=64
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
Up,Sp,_=np.linalg.svd(W['W_proj.3'])
Uo,So,Vo=np.linalg.svd(OV(3,1))
U5,S5,_=np.linalg.svd(OV(3,5))
prev=0
for k in range(18,40):
    c=np.linalg.svd(Up[:,:k].T@Uo[:,:k],compute_uv=False)
    sh=(c**2).sum()
    print(k,'shared dims',round(float(sh),2),'marginal',round(float(sh-prev),2))
    prev=sh
# spectrum of combined projector
Pm=Up[:,:40]@np.diag(Sp[:40]/Sp[0])@Up[:,:40].T
```
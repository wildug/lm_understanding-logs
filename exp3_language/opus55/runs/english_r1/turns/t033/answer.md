```python
import numpy as np
for l in range(4):
    lw=W[f'ln1_w.{l}']
    for h in range(6):
        V=W[f'W_v.{l}'][64*h:64*h+64]*lw; O=W[f'W_o.{l}'][:,64*h:64*h+64]
        s=np.linalg.svd(O@V,compute_uv=False)
        tot=(s**2).sum(); c=np.cumsum(s**2)/tot
        print(f'L{l}H{h} OV sv',np.round(s[:30]/s[0],2),' n90',int((c<0.9).sum())+1,' n99',int((c<0.99).sum())+1)
```
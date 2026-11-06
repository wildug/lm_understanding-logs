<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=200)
hd=64
# L3H4 OV spectrum
l=3;j=4;s=slice(j*hd,(j+1)*hd);g=W['ln1_w.3']
OV=W['W_o.3'][:,s]@(W['W_v.3'][s]*g)
sv=np.linalg.svd(OV,compute_uv=False)
print('L3H4 OV sv',np.round(sv[:40],1))
print('L3H4 Wo col sv',np.round(np.linalg.svd(W['W_o.3'][:,s],compute_uv=False)[:40],1))
print('L3H4 Wv sv',np.round(np.linalg.svd(W['W_v.3'][s],compute_uv=False)[:40],2))
sp=np.linalg.svd(W['W_proj.3'],compute_uv=False)
print('L3 proj sv',np.round(sp[:60],1))
for l in range(4):
    sp=np.linalg.svd(W[f'W_proj.{l}'],compute_uv=False)
    print(l,'proj sv',np.round(sp[:40],1))
# all L3 heads OV outputs combined
Wo3=W['W_o.3']; sv3=np.linalg.svd(Wo3,compute_uv=False); print('W_o.3 full sv',np.round(sv3[:60:2],1))
```
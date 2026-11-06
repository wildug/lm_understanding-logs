```python
import numpy as np
hd=64
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
np.set_printoptions(linewidth=200, precision=3, suppress=True)
OV1=hm(0,1)[3]@hm(0,1)[2]; OV5=hm(0,5)[3]@hm(0,5)[2]
OV1/=np.linalg.norm(OV1); OV5/=np.linalg.norm(OV5)
s=np.linalg.svd(np.concatenate([OV1,OV5],0),compute_uv=False)
print(s[:40]); print(s[1:40]/s[:39])
# Wv only
Wv=np.concatenate([hm(0,1)[2],hm(0,5)[2]],0)
s=np.linalg.svd(Wv,compute_uv=False); print('Wv stack',s[:40])
print(np.sort(W['ln1_w.0'])[::-1][:60])
print(np.histogram(W['ln1_w.0'],bins=20))
```
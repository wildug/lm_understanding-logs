```python
import numpy as np
w0=W['ln1_w.0']
sa=slice(192,256)
V3=W['W_v.0'][sa]*w0; OV3=W['W_o.0'][:,sa]@V3
_,_,vt=np.linalg.svd(V3); T=vt[:24].T
for l in range(1,4):
    w=W[f'ln1_w.{l}']
    for h in range(6):
        s=slice(64*h,64*h+64)
        Q=W[f'W_q.{l}'][s]*w; K=W[f'W_k.{l}'][s]*w
        M=Q.T@K
        dup=T.T@M@T; ind=T.T@M@OV3@T
        e1=np.linalg.eigvalsh((dup+dup.T)/2); e2=np.linalg.eigvalsh((ind+ind.T)/2)
        print(f'L{l}H{h} dup eig', np.round(e1[:3],2), np.round(e1[-3:],2), '  ind eig', np.round(e2[:3],2), np.round(e2[-4:],2))
```
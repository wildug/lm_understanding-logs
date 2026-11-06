```python
import numpy as np
d=384;hd=64
def heads(l):
    lw=W[f'ln1_w.{l}']
    res=[]
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s]*lw; K=W[f'W_k.{l}'][s]*lw; V=W[f'W_v.{l}'][s]*lw
        O=W[f'W_o.{l}'][:,s]
        res.append((Q,K,V,O))
    return res
for l in range(4):
    for j,(Q,K,V,O) in enumerate(heads(l)):
        QK=Q.T@K; OV=O@V
        sq=np.linalg.svd(QK,compute_uv=False); so=np.linalg.svd(OV,compute_uv=False)
        er=lambda s:(s.sum()**2/(s**2).sum())
        # symmetric vs antisym part of QK
        S=(QK+QK.T)/2;A=(QK-QK.T)/2
        ev=np.linalg.eigvals(OV); 
        print(f'L{l}H{j} QK top {np.round(sq[:5],2)} er {er(sq):.1f} sym/anti {np.linalg.norm(S)/np.linalg.norm(A):.2f} trQK/norm {np.trace(QK)/np.linalg.norm(QK):.2f} | OV top {np.round(so[:4],2)} er {er(so):.1f} trOV/norm {np.trace(OV)/np.linalg.norm(OV):.2f}')
```
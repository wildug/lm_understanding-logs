```python
import numpy as np
def heads(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*64,(j+1)*64)
    Q=W[f'W_q.{l}'][s]*lw; K=W[f'W_k.{l}'][s]*lw; V=W[f'W_v.{l}'][s]*lw; O=W[f'W_o.{l}'][:,s]
    return Q.T@K, O@V
for l in range(1,4):
    QK=[heads(l,j)[0] for j in range(6)]; OV=[heads(l,j)[1] for j in range(6)]
    cq=np.array([[np.sum(QK[a]*QK[b])/np.linalg.norm(QK[a])/np.linalg.norm(QK[b]) for b in range(6)] for a in range(6)])
    co=np.array([[np.sum(OV[a]*OV[b])/np.linalg.norm(OV[a])/np.linalg.norm(OV[b]) for b in range(6)] for a in range(6)])
    print('layer',l,'QK cos\n',np.round(cq,2),'\nOV cos\n',np.round(co,2))
```
```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
for l in range(4):
    QK=[];OV=[]
    for g in range(6):
        q,k,v,o=headmats(l,g); QK.append((q.T@k).ravel()); OV.append((o@v).ravel())
    QK=np.array(QK); OV=np.array(OV)
    cq=(QK@QK.T)/np.outer(np.linalg.norm(QK,axis=1),np.linalg.norm(QK,axis=1))
    co=(OV@OV.T)/np.outer(np.linalg.norm(OV,axis=1),np.linalg.norm(OV,axis=1))
    print('layer',l,'QK cos\n',cq.round(2),'\nOV cos\n',co.round(2))
```
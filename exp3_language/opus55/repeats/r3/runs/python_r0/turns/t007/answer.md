```python
import numpy as np
for l in range(2):
    for j in range(6):
        QK=HM[l][j][0]/8 if False else None
hd=64
for l in range(4):
    w1=W[f'ln1_w.{l}']
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1
        QK=Wq.T@Wk/8
        sv=np.linalg.svd(QK,compute_uv=False)
        print(f'L{l}H{j} top sv*384:',np.round(sv[:8]*384,1), ' sv[20],sv[40]*384', np.round(sv[[20,40]]*384,2))
```
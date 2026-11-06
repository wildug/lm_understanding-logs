```python
import numpy as np
w0=W['ln1_w.0']; b0=W['ln1_b.0']
OV5=W['W_o.0'][:,320:384]@(W['W_v.0'][320:384]*w0)
_,_,vt5=np.linalg.svd(OV5); P=vt5[:2]
for h in range(6):
    s=slice(64*h,64*h+64)
    Q=W['W_q.0'][s]*w0; K=W['W_k.0'][s]*w0
    m=P@Q.T@K@P.T/8
    qb=(W['W_q.0'][s]@b0)@K@P.T/8
    print(h, np.round(m,3).tolist(), 'qbias->keyP', np.round(qb,3), ' P.b0 =', np.round(P@b0,3))
```
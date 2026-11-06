```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs)
lb=W['ln1_b.0']
D4=svd(W['W_o.0'][:,4*64:5*64]@g('W_v.0',4))[2][:4].T
for kp in [22,26,30]:
    P=Vt[:kp].T
    B=np.linalg.qr(np.hstack([P,lb[:,None],D4]))[0]
    Pc=np.eye(384)-B@B.T
    sV=np.linalg.svd(W['W_v.0']@Pc,compute_uv=False)
    sQK=np.linalg.svd(np.vstack([W['W_q.0'],W['W_k.0']])@Pc,compute_uv=False)
    sAll=np.linalg.svd(np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])@Pc,compute_uv=False)
    print('kp',kp,'removed',B.shape[1])
    print('  V all heads:',np.round(sV[:34],2))
    print('  QK all     :',np.round(sQK[:34],2))
    print('  QKV all    :',np.round(sAll[:34],2))
```
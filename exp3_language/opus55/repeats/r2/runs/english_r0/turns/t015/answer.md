```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
q,k,v,o = head_mats(0,2)
OV02 = o@v
U,s,Vt = np.linalg.svd(OV02)
T = Vt[:24].T
Tout = OV02@T   # where token info of previous token is written
rng=np.random.default_rng(0)
R = np.linalg.qr(rng.standard_normal((384,24)))[0]
def stats(A):
    Sy=(A+A.T)/2; e=np.linalg.eigvalsh(Sy)
    return 'tr %+.3f  pos %d/%d  maxe %.3f mine %.3f' % (np.trace(A), (e>0).sum(), len(e), e.max(), e.min())
for l in [1,2,3]:
    for j in range(6):
        q,k,v,o = head_mats(l,j)
        M = q.T@k/8
        print(f'L{l}H{j} tok-tok:', stats(T.T@M@T), ' | tok->prevtok:', stats(T.T@M@Tout), ' | rand:', stats(R.T@M@R))
```
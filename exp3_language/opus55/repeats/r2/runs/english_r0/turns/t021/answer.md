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
rng=np.random.default_rng(0)
def trn(A): return np.trace(A)/np.linalg.norm(A)
for kdim in [12,20,28]:
    T = Vt[:kdim].T
    print('kdim',kdim)
    for (l,j) in [(1,1),(1,2),(2,0),(2,1),(2,2),(2,3),(2,4),(2,5),(3,0),(3,1),(3,2),(3,3),(3,4),(3,5)]:
        qq,kk,_,_ = head_mats(l,j); M=qq.T@kk/8
        A = T.T@M@OV02@T
        null=[]
        for r in range(100):
            Q = np.linalg.qr(rng.standard_normal((384,384)))[0]
            Ar = T.T@M@(Q@OV02@Q.T)@T   # random rotation of OV (keeps spectrum)
            null.append(trn(Ar))
        null=np.array(null)
        print(f'  L{l}H{j} ind tr/|A| %+.2f  null mean %+.2f sd %.2f  z %.1f' % (trn(A), null.mean(), null.std(), (trn(A)-null.mean())/null.std()))
```
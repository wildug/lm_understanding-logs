```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
q,k,v,o = head_mats(0,2)
OV02 = o@v
U,s,Vt = np.linalg.svd(OV02)
for kdim in [32,40]:
    T = Vt[:kdim].T
    qq,kk,_,_ = head_mats(3,1); M=qq.T@kk/8
    A = T.T@M@OV02@T
    e = np.linalg.eigvals(A); e=e[np.argsort(-e.real)]
    print('L3H1 ind eig real', kdim, e.real.round(3))
    Sy=(A+A.T)/2; print('   sym eig', np.sort(np.linalg.eigvalsh(Sy))[::-1].round(3))
    for (l,j) in [(1,2),(1,1)]:
        qq,kk,_,_ = head_mats(l,j); M=qq.T@kk/8
        A = T.T@M@T
        print(f'L{l}H{j} tok-tok sym eig', np.sort(np.linalg.eigvalsh((A+A.T)/2)).round(3))
```
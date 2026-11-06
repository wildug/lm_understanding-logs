```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s_ = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s_]*w[None,:], W[f'W_k.{l}'][s_]*w[None,:], W[f'W_v.{l}'][s_]*w[None,:], W[f'W_o.{l}'][:, s_]
q,k,v,o = head_mats(0,2)
U,s,Vt = np.linalg.svd(o@v); T = Vt[:28].T
# key-side: which token directions affect the score most, independent of query: use M^T restricted: score contribution = q^T M k ; key token sensitivity matrix: (M T) -> 384 x 28 ; take svd
for l in [1,2,3]:
    for j in range(6):
        qq,kk,vv,oo = head_mats(l,j); M=qq.T@kk/8
        KT = M@T     # query-any x key-token
        sv = np.linalg.svd(KT, compute_uv=False)
        QT = T.T@M   # query-token x key-any
        sq = np.linalg.svd(QT, compute_uv=False)
        print(f'L{l}H{j} key-token sv', sv[:6].round(3), 'top share %.2f'%(sv[0]**2/(sv**2).sum()), '| query-token sv', sq[:4].round(3), 'share %.2f'%(sq[0]**2/(sq**2).sum()))
```
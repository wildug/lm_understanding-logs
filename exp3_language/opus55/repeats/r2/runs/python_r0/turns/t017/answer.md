```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
def fold(l):
    w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}']*w, W[f'W_k.{l}']*w, W[f'W_v.{l}']*w, W[f'W_o.{l}']
F={l:fold(l) for l in range(4)}
q0,k0,v0,o0=F[0]
OV0={j:o0[:,S(j)]@v0[S(j)] for j in range(6)}
def eigstats(M,top=20):
    ev=np.linalg.eigvals(M); idx=np.argsort(-np.abs(ev))
    e=ev[idx[:top]]
    return ev.real.sum()/np.abs(ev).sum(), e.real.sum()/np.abs(e).sum()
for l in range(1,4):
    q,k,v,o=F[l]
    for j in range(6):
        QK=q[S(j)].T@k[S(j)]
        res=[]
        for pj in range(6):
            a,b=eigstats(QK@OV0[pj])
            res.append(f'L0H{pj}:{a:+.2f}/{b:+.2f}')
        print(f'L{l}H{j}',' '.join(res))
```
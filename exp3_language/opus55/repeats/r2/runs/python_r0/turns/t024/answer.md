```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
def fold(l):
    w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}']*w, W[f'W_k.{l}']*w, W[f'W_v.{l}']*w, W[f'W_o.{l}']
F={l:fold(l) for l in range(4)}
q0,k0,v0,o0=F[0]; q1,k1,v1,o1=F[1]
OV5=o0[:,S(5)]@v0[S(5)]; OV1=o0[:,S(1)]@v0[S(1)]
def ep(M):
    ev=np.linalg.eigvals(M); return ev.real.sum()/np.abs(ev).sum()
for l in [2,3]:
    q,k,v,o=F[l]
    for j in range(6):
        QK=q[S(j)].T@k[S(j)]
        row=[]
        for h in range(6):
            OVL1=o1[:,S(h)]@v1[S(h)]
            M=OV5.T@QK@OVL1@OV5
            row.append(f'{ep(M):+.2f}')
        # also 1-token induction for reference and query=prev-token vs key=prev token (same position matching)
        print(f'L{l}H{j} 2-gram via L1H0..5:', ' '.join(row), f'| ind1 {ep(QK@OV5):+.2f} | prevprev-match {ep(OV5.T@QK@OV5):+.2f}')
```
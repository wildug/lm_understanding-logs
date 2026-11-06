```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
OVs = {}
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo = head_mats(l,j)
        OVs[(l,j)] = Wo@Wv
for l in [1,2,3]:
    for j in range(6):
        Wq,Wk,Wv,Wo = head_mats(l,j)
        out=[]
        for src in [(0,2),(0,3)]:
            A = (Wq.T@Wk/8) @ OVs[src]      # key side reads OV output
            # eigenvalues of A = Wq^T (Wk OV) -> nonzero eigs = eigs of (Wk OV) Wq^T  (64x64)
            ev = np.linalg.eigvals((Wk@OVs[src]) @ Wq.T)/8
            ev = ev[np.argsort(-np.abs(ev))]
            tr = ev.real.sum()
            out.append('src L%dH%d tr %.2f  top: %s' % (src[0],src[1], tr, ' '.join('%.2f%+.2fi'%(e.real,e.imag) for e in ev[:5])))
        print(f'L{l}H{j}', ' | '.join(out))
```
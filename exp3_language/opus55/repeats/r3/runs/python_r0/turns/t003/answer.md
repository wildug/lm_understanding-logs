```python
import numpy as np
d=384; hd=64
def heads(l):
    w1=W[f'ln1_w.{l}']
    out=[]
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]*w1[None,:]; Wk=W[f'W_k.{l}'][s]*w1[None,:]; Wv=W[f'W_v.{l}'][s]*w1[None,:]
        Wo=W[f'W_o.{l}'][:,s]
        out.append(dict(Wq=Wq,Wk=Wk,Wv=Wv,Wo=Wo,QK=Wq.T@Wk/8,OV=Wo@Wv))
    return out
H=[heads(l) for l in range(4)]
for l in range(4):
    for j in range(6):
        h=H[l][j]; QK=h['QK']
        S=(QK+QK.T)/2; A=(QK-QK.T)/2
        ev=np.linalg.eigvals(QK)
        ev=ev[np.argsort(-abs(ev))][:6]
        # bias-term: query from ln1_b
        b=W[f'ln1_b.{l}']
        print(f'L{l}H{j} |QK|={np.linalg.norm(QK):.2f} sym={np.linalg.norm(S):.2f} anti={np.linalg.norm(A):.2f} trace={np.trace(QK):.2f} |OV|={np.linalg.norm(h["OV"]):.2f} trOV={np.trace(h["OV"]):.2f}', ' top eig', np.round(ev,2))
```
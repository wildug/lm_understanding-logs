```python
import numpy as np
d=384
def heads(l):
    w=W[f'ln1_w.{l}']
    out=[]
    for h in range(6):
        s=slice(64*h,64*h+64)
        out.append(dict(Q=W[f'W_q.{l}'][s]*w, K=W[f'W_k.{l}'][s]*w, V=W[f'W_v.{l}'][s]*w, O=W[f'W_o.{l}'][:,s]))
    return out
H=[heads(l) for l in range(4)]
def ratio(R,X):  # R reader (k x d), X writer output matrix (d x m)
    return (np.linalg.norm(R@X)/np.linalg.norm(X))/(np.linalg.norm(R)/np.sqrt(d))
for la in range(3):
    for a in range(6):
        OV=H[la][a]['O']@H[la][a]['V']
        for kind in 'QKV':
            row=[]
            for lb in range(la+1,4):
                row.append(' '.join(f'{ratio(H[lb][b][kind],OV):4.1f}' for b in range(6)))
            print(f'L{la}H{a} {kind}-read by later layers:', ' | '.join(row))
```
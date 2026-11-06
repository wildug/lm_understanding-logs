```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
d=384
def heads(l):
    w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}']*w1[None,:]; Wk=W[f'W_k.{l}']*w1[None,:]; Wv=W[f'W_v.{l}']*w1[None,:]; Wo=W[f'W_o.{l}']
    out=[]
    for j in range(6):
        s=slice(64*j,64*j+64)
        out.append((Wq[s],Wk[s],Wv[s],Wo[:,s]))
    return out
H={l:heads(l) for l in range(4)}
for l in range(4):
    print('ln1_w',l, np.percentile(W[f'ln1_w.{l}'],[0,5,25,50,75,95,100]))
    print('ln2_w',l, np.percentile(W[f'ln2_w.{l}'],[0,5,25,50,75,95,100]))
# composition scores
def fn(a): return np.linalg.norm(a)
for l2 in range(1,4):
    for j2 in range(6):
        q,k,v,o=H[l2][j2]
        QK=q.T@k; OV2=o@v
        rows=[]
        for l1 in range(l2):
            for j1 in range(6):
                q1,k1,v1,o1=H[l1][j1]
                OV=o1@v1
                Kc=fn(QK@OV)/(fn(QK)*fn(OV)); Qc=fn(QK.T@OV)/(fn(QK)*fn(OV)); Vc=fn(OV2@OV)/(fn(OV2)*fn(OV))
                rows.append(f'L{l1}H{j1}:K{Kc:.2f}/Q{Qc:.2f}/V{Vc:.2f}')
        print(f'L{l2}H{j2}', ' '.join(rows))
```
```python
import numpy as np
hd=64
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def QK(l,h):
    s=slice(h*hd,(h+1)*hd); w=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
def ev_summary(M,k=10):
    ev=np.linalg.eigvals(M); ev=ev[np.argsort(-np.abs(ev))][:k]
    return np.round(ev,2)
for l2 in [1,2,3]:
    for h2 in range(6):
        A=QK(l2,h2)
        row=[]
        for l1 in range(l2):
            for h1 in range(6):
                O=OV(l1,h1)
                kc=np.linalg.norm(A@O)/(np.linalg.norm(A)*np.linalg.norm(O))
                qc=np.linalg.norm(O.T@A)/(np.linalg.norm(A)*np.linalg.norm(O))
                row.append(f'{l1}{h1}:K{kc:.2f}/Q{qc:.2f}')
        print(l2,h2,' '.join(row))
```
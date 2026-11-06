```python
import numpy as np
hd=64
def QK(l,h):
    s=slice(h*hd,(h+1)*hd); w=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
Asum=np.zeros((384,384))
for h in range(6):
    A=QK(1,h); S=(A+A.T)/2
    e=np.sort(np.linalg.eigvalsh(S))
    print(h,'neg',np.round(e[:36],2))
    print('  pos',np.round(e[::-1][:10],2))
    Asum+=S
e=np.sort(np.linalg.eigvalsh(Asum)); print('sum neg',np.round(e[:40],2)); print('sum pos',np.round(e[::-1][:12],2))
```
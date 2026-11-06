```python
import numpy as np
hs=lambda j: slice(64*j,64*j+64)
def QK(l,j):
    s=hs(j); d=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*d).T@(W[f'W_k.{l}'][s]*d)
def OV(l,j):
    s=hs(j); d=W[f'ln1_w.{l}']; return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*d)
for (w1,r) in [((0,2),(3,1)),((1,3),(3,1)),((2,1),(3,1)),((1,2),(3,1)),((0,2),(2,2)),((0,2),(1,2))]:
    M=QK(*r)@OV(*w1)
    ev=np.linalg.eigvals(M); ev=ev[np.argsort(-np.abs(ev))][:40]
    print(f'QK{r}@OV{w1}: ', ' '.join(f'{e.real:+.2f}{e.imag:+.2f}j' if abs(e.imag)>1e-6 else f'{e.real:+.2f}' for e in ev))
    sv=np.linalg.svd(M,compute_uv=False); print('   sv',np.round(sv[:40],2))
```
```python
import numpy as np
hd=64
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def QK(l,h):
    s=slice(h*hd,(h+1)*hd); w=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
O2=OV(0,2)
for l in [1,2,3]:
    for h in range(6):
        M=QK(l,h)@O2
        ev=np.linalg.eigvals(M)
        top=ev[np.argsort(-np.abs(ev))[:20]]
        pos=np.sum(top.real)/np.sum(np.abs(top))
        print(l,h,'|M|',round(float(np.linalg.norm(M)),2),'tr',round(float(np.trace(M)),2),'posfrac',round(float(pos),2),np.round(top[:6],2))
```
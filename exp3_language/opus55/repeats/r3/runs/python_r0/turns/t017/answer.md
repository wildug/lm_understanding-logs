```python
import numpy as np
hd=64
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
for j in range(6):
    Wq,Wk,_,_=hm(0,j); QK=Wq.T@Wk/8*384
    ev=np.linalg.eigvals(QK); ev=ev[np.argsort(-abs(ev))]
    ev=ev[:30]
    print(f'L0H{j}', ' '.join(f'{abs(e):.0f}@{np.degrees(np.angle(e)):.0f}' for e in ev if np.angle(e)>=-1e-9))
```
```python
import numpy as np
hd=64
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
OV5=hm(0,5)[3]@hm(0,5)[2]; OV1=hm(0,1)[3]@hm(0,1)[2]
np.set_printoptions(linewidth=200, precision=3, suppress=True)
for (l,j) in [(2,1),(3,1),(3,5),(2,2)]:
    Wq,Wk,Wv,Wo=hm(l,j)
    M=Wq.T@Wk@OV5
    ev=np.linalg.eigvals(M); ev=ev[np.argsort(-abs(ev))][:45]
    print(f'L{l}H{j}', ' '.join(f'{e.real:.2f}{e.imag:+.2f}j' for e in ev))
```
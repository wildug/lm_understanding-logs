```python
import numpy as np
hd=64
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
Wq,Wk,_,_=hm(0,5); QK5=Wq.T@Wk/8*384
ev,V=np.linalg.eig(QK5); o=np.argsort(-abs(ev)); ev=ev[o]; V=V[:,o]
sel=[i for i in range(16) if ev[i].imag>1e-6 and abs(ev[i])>20]
print('H5 phases', [int(np.degrees(np.angle(ev[i]))) for i in sel])
for l in [1,2,3]:
    for j in range(6):
        Wq,Wk,_,_=hm(l,j); QKb=Wq.T@Wk/8*384
        r=[V[:,i].conj()@QKb@V[:,i] for i in sel]
        print(f'L{l}H{j}', ' '.join(f'{abs(x):.1f}@{np.degrees(np.angle(x)):.0f}' for x in r))
```
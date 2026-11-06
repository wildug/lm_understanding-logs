```python
import numpy as np
hd=64
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
QK={}
for l,j in [(0,0),(0,1),(0,2),(0,3),(0,5)]:
    Wq,Wk,_,_=hm(l,j); QK[j]=Wq.T@Wk/8*384
ev,V=np.linalg.eig(QK[5])
o=np.argsort(-abs(ev)); ev=ev[o]; V=V[:,o]
for i in range(24):
    v=V[:,i]; 
    if ev[i].imag< -1e-6: continue
    r=[v.conj()@QK[j]@v/(v.conj()@v) for j in [1,0,2,3]]
    print(f'H5 eig {abs(ev[i]):.0f}@{np.degrees(np.angle(ev[i])):.0f} | H1 rq {abs(r[0]):.1f}@{np.degrees(np.angle(r[0])):.0f}  H0 {abs(r[1]):.1f}@{np.degrees(np.angle(r[1])):.0f} H2 {abs(r[2]):.1f}@{np.degrees(np.angle(r[2])):.0f} H3 {abs(r[3]):.1f}@{np.degrees(np.angle(r[3])):.0f}')
```
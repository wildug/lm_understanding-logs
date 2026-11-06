```python
import numpy as np
hd=64
def headmats(l):
    w1=W[f'ln1_w.{l}']
    res=[]
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1
        Wo=W[f'W_o.{l}'][:,s]
        res.append((Wq.T@Wk, Wo@Wv, Wq, Wk, Wv, Wo))
    return res
HM=[headmats(l) for l in range(4)]
def nrm(a): return np.linalg.norm(a)
np.set_printoptions(linewidth=220, precision=3, suppress=True)
for lb in [1,2,3]:
    print('=== later layer',lb)
    for jb in range(6):
        QK,OVb,Wq,Wk,Wv,Wo=HM[lb][jb]
        kc=[];qc=[];vc=[]
        for la in range(lb):
            for ja in range(6):
                OVa=HM[la][ja][1]
                kc.append(nrm(Wk@OVa)/(nrm(Wk)*nrm(OVa)))
                qc.append(nrm(Wq@OVa)/(nrm(Wq)*nrm(OVa)))
                vc.append(nrm(Wv@OVa)/(nrm(Wv)*nrm(OVa)))
        print(f'L{lb}H{jb} K:',np.round(np.array(kc)*10,2))
        print(f'L{lb}H{jb} Q:',np.round(np.array(qc)*10,2))
```
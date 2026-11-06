```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
rng=np.random.default_rng(0)
def heads(l):
    w=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}']*w[None,:]; Wk=W[f'W_k.{l}']*w[None,:]; Wv=W[f'W_v.{l}']*w[None,:]; Wo=W[f'W_o.{l}']
    H=[]
    for j in range(6):
        s=slice(64*j,64*j+64)
        H.append(dict(QK=Wq[s].T@Wk[s], OV=Wo[:,s]@Wv[s], Q=Wq[s], K=Wk[s], V=Wv[s], O=Wo[:,s]))
    return H
HS=[heads(l) for l in range(4)]
def comp(M,OV):
    return np.linalg.norm(M@OV)/(np.linalg.norm(M)*np.linalg.norm(OV))
# baseline: random orthogonal rotation of OV output space
Qr=np.linalg.qr(rng.standard_normal((384,384)))[0]
for la in range(3):
    for lb in range(la+1,4):
        print(f'--- A in L{la}, B in L{lb}: rows A heads; cols B heads; K-comp / Q-comp / V-comp')
        for a in range(6):
            OV=HS[la][a]['OV']
            kc=[comp(HS[lb][b]['K'],OV) for b in range(6)]
            qc=[comp(HS[lb][b]['Q'],OV) for b in range(6)]
            vc=[comp(HS[lb][b]['V'],OV) for b in range(6)]
            kb=np.mean([comp(HS[lb][b]['K'],Qr@OV) for b in range(6)])
            print(f'A=L{la}H{a} K',np.array(kc),' Q',np.array(qc),' V',np.array(vc),' base %.3f'%kb)
```
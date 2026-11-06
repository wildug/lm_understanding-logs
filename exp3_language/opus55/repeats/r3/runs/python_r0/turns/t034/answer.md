```python
import numpy as np
hd=64
np.set_printoptions(linewidth=220, precision=2, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
def orth(M,k): U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k]
OV0={j:hm(0,j)[3]@hm(0,j)[2] for j in range(6)}
T=orth(np.concatenate([OV0[1]/np.linalg.norm(OV0[1]),OV0[5]/np.linalg.norm(OV0[5])]),22)
B=orth(np.concatenate([OV0[4].T/np.linalg.norm(OV0[4]),OV0[0].T/np.linalg.norm(OV0[0])]),4)
for l in range(4):
    b=W[f'ln1_b.{l}']
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Wq,Wk,_,_=hm(l,j)
        qb=W[f'W_q.{l}'][s]@b
        c=Wk.T@qb/8
        cT=T@c; cB=B@c
        print(f'L{l}H{j} |c|={np.linalg.norm(c)*19.6:.1f}  T-part={np.linalg.norm(cT)*19.6:.1f}  B-part={np.linalg.norm(cB)*19.6:.1f}  frac T={np.linalg.norm(cT)**2/np.linalg.norm(c)**2:.2f} B={np.linalg.norm(cB)**2/np.linalg.norm(c)**2:.2f}')
```
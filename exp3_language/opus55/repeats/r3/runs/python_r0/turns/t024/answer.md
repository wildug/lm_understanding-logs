```python
import numpy as np
hd=64
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
def orth(M,k): U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k]
OV={j:hm(0,j)[3]@hm(0,j)[2] for j in range(6)}
T=orth(np.concatenate([OV[1]/np.linalg.norm(OV[1]),OV[5]/np.linalg.norm(OV[5])]),22)
P=orth(np.concatenate([hm(0,j)[i]/np.linalg.norm(hm(0,j)[i]) for j in [5] for i in [0,1]]),30)
Ain=orth(np.concatenate([OV[4]/np.linalg.norm(OV[4]),OV[0]/np.linalg.norm(OV[0])]),3)
w1=W['ln1_w.0']; b1=W['ln1_b.0']
def frac(x,B): return float(np.linalg.norm(B@x)**2/np.linalg.norm(x)**2)
for j in [0,2,3,4]:
    Wq,Wk,Wv,Wo=hm(0,j); QK=Wq.T@Wk/8*384
    U,S,Vt=np.linalg.svd(QK)
    for r in range(3):
        u=U[:,r]; v=Vt[r]
        print(f'L0H{j} sv{r} {S[r]:.1f}: q-dir T={frac(u,T):.2f} P={frac(u,P):.2f} Ain={frac(u,Ain):.2f} w1-weighted={float((w1*u**2).sum()):.2f} | k-dir T={frac(v,T):.2f} P={frac(v,P):.2f} Ain={frac(v,Ain):.2f} | cos(u,v)={u@v:.2f}')
    # V input
    Uo,So,Vo=np.linalg.svd(OV[j])
    for r in range(2):
        print(f'   OV in-dir{r} {So[r]:.2f}: T={frac(Vo[r],T):.2f} P={frac(Vo[r],P):.2f} Ain={frac(Vo[r],Ain):.2f}')
```
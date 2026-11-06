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
P=orth(np.concatenate([hm(0,j)[i]/np.linalg.norm(hm(0,j)[i]) for j in [1,5] for i in [0,1]]),40)
Aout=orth(np.concatenate([OV[4].T/np.linalg.norm(OV[4]),OV[0].T/np.linalg.norm(OV[0])]),4)
O5=orth(OV[5].T,22); O1=orth(OV[1].T,22); O2=orth(OV[2].T,8); O3=orth(OV[3].T,8)
spaces=dict(T=T,P=P,Aout=Aout,O5=O5,O1=O1,O2=O2,O3=O3)
def frac(x,B): return float(np.linalg.norm(B@x)**2/np.linalg.norm(x)**2)
print('P vs T overlap', np.round(np.linalg.svd(P@T.T,compute_uv=False)[:5],2), ' P vs Aout', np.round(np.linalg.svd(P@Aout.T,compute_uv=False),2))
for l in [1,2]:
    for j in range(6):
        Wq,Wk,Wv,Wo=hm(l,j); QK=Wq.T@Wk/8
        U,S,Vt=np.linalg.svd(QK)
        for r in range(2):
            print(f'L{l}H{j} sv{r} {S[r]*384:.0f} q:',' '.join(f'{k}={frac(U[:,r],B):.2f}' for k,B in spaces.items()),' | k:',' '.join(f'{k}={frac(Vt[r],B):.2f}' for k,B in spaces.items()))
```
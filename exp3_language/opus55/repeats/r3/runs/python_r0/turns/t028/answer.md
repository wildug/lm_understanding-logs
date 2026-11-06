```python
import numpy as np
hd=64
np.set_printoptions(linewidth=200, precision=2, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
def orth(M,k): U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k]
OV={j:hm(0,j)[3]@hm(0,j)[2] for j in range(6)}
T=orth(np.concatenate([OV[1]/np.linalg.norm(OV[1]),OV[5]/np.linalg.norm(OV[5])]),22)
P=orth(np.concatenate([hm(0,j)[i]/np.linalg.norm(hm(0,j)[i]) for j in [1,5] for i in [0,1]]),30)
# remove T from P
P=P-(P@T.T)@T; P=orth(P,30)
src={'T':T,'P':P}
for j in range(6):
    k={0:2,1:22,2:6,3:4,4:2,5:22}[j]
    src[f'o{j}']=orth(OV[j].T,k)
Um,Sm,_=np.linalg.svd(W['W_proj.0'],full_matrices=False)
src['mlp0']=Um[:,:40].T
names=list(src)
for l in [1]:
    for j in range(6):
        Wq,Wk,Wv,Wo=hm(l,j); QK=Wq.T@Wk/8
        tab=np.zeros((len(names),len(names)))
        for a,na in enumerate(names):
            for b,nb in enumerate(names):
                A=src[na];B=src[nb]
                tab[a,b]=np.linalg.norm(A@QK@B.T)/np.sqrt(A.shape[0]*B.shape[0])*384
        print(f'L{l}H{j} rows=query src, cols=key src', names)
        print(tab)
```
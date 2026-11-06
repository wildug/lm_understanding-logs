```python
import numpy as np
hd=64
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
U,S,Vt=np.linalg.svd(hm(0,1)[3]@hm(0,1)[2]); T1=Vt[:22]
U,S,Vt=np.linalg.svd(hm(0,5)[3]@hm(0,5)[2]); T5=Vt[:22]
# combined token subspace: top 22 of stacked
Bst=np.concatenate([T1,T5],0); _,_,Vt=np.linalg.svd(Bst); T=Vt[:22]
def idscore(M):
    return np.trace(M)/(np.linalg.norm(M)*np.sqrt(M.shape[0]))
for lb in [1,2,3]:
    for jb in range(6):
        Wq,Wk,Wv,Wo=hm(lb,jb); QK=Wq.T@Wk
        out=[]
        for (la,ja) in [(0,1),(0,5),(0,0),(0,4)]:
            Wqa,Wka,Wva,Woa=hm(la,ja); OVa=Woa@Wva
            M=T@QK@OVa@T.T
            out.append(idscore(M))
        out.append(idscore(T@QK@T.T))
        # OV copy-ish: T @ OV_B @ T
        OVb=Wo@Wv
        out.append(idscore(T@OVb@T.T))
        print(f'L{lb}H{jb}', ' K-ind(H1) %.2f K-ind(H5) %.2f K(H0) %.2f K(H4) %.2f  tok-tok %.2f  OVcopyT %.2f'%tuple(out))
```
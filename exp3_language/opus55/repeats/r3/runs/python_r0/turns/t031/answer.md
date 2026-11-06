```python
import numpy as np
hd=64
np.set_printoptions(linewidth=220, precision=2, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
def orth(M,k): U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k]
OV={(l,j):hm(l,j)[3]@hm(l,j)[2] for l in range(1) for j in range(6)}
T=orth(np.concatenate([OV[0,1]/np.linalg.norm(OV[0,1]),OV[0,5]/np.linalg.norm(OV[0,5])]),40)
for (l,j) in [(1,1),(1,2),(1,3),(1,4),(1,5),(2,2),(3,5)]:
    Wq,Wk,_,_=hm(l,j); QK=Wq.T@Wk*384/8
    M=T@QK@T.T; S=(M+M.T)/2
    e=np.sort(np.linalg.eigvalsh(S))
    print(f'L{l}H{j} sym eig (sorted):', e[:30], '...', e[-6:])
# summed over L1 heads
S=0
for j in range(1,6):
    Wq,Wk,_,_=hm(1,j); QK=Wq.T@Wk*384/8; M=T@QK@T.T; S=S+(M+M.T)/2
print('sum L1H1-5', np.sort(np.linalg.eigvalsh(S))[:32])
```
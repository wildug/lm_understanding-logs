```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
def outsp(M,k): return np.linalg.svd(M,full_matrices=False)[0][:,:k]
P=insp(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4)]),20)
T=insp(np.vstack([rd('W_v',0,1),rd('W_v',0,5)]),27)
T=np.linalg.qr(T-P@(P.T@T))[0]
dirs={}
for (l,j) in [(0,0),(0,3),(1,0),(1,1),(1,2),(1,3),(1,4),(1,5),(2,0),(2,3),(2,4)]:
    A=rd('W_q',l,j).T@rd('W_k',l,j)
    KT=A@T          # all query dirs -> key token coords (384 x 27)
    u,s,vt=np.linalg.svd(KT,full_matrices=False)
    dirs[(l,j)]=vt[0]
    print(f'L{l}H{j} key-token pref sv',' '.join(f'{x:.2f}' for x in s[:5]))
keys=list(dirs)
D=np.array([dirs[k] for k in keys])
C=np.abs(D@D.T)
print('cos matrix (abs) rows:',[f'L{l}H{j}' for l,j in keys])
for i,k in enumerate(keys): print(f'L{k[0]}H{k[1]}',' '.join(f'{x:.2f}' for x in C[i]))
```
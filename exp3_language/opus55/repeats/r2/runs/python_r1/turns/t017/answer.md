```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
P=insp(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4)]),20)
T=insp(np.vstack([rd('W_v',0,1),rd('W_v',0,5)]),27)
T=np.linalg.qr(T-P@(P.T@T))[0]
for (l,j) in [(1,0),(1,1),(1,2),(1,3),(1,4),(1,5),(3,5),(2,1),(3,1)]:
    A=T.T@(rd('W_q',l,j).T@rd('W_k',l,j))@T
    S=(A+A.T)/2; e=np.linalg.eigvalsh(S)
    print(f'L{l}H{j} TT sym eig: neg',' '.join(f'{x:.2f}' for x in e[:5]),' pos',' '.join(f'{x:.2f}' for x in e[::-1][:4]),f' trace {np.trace(A):.2f} |A| {np.linalg.norm(A):.2f}')
```
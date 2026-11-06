```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
T=insp(np.vstack([rd('W_v',0,j) for j in [1,2,3,5]]),27)
O5=ov(0,5)
for (l,j) in [(3,5),(2,1)]:
    A=rd('W_q',l,j).T@rd('W_k',l,j)
    for nm,B in [('cur>cur',T.T@A@T),('cur>prev5',T.T@A@O5@T)]:
        e=np.sort(np.linalg.eigvalsh((B+B.T)/2))[::-1]
        print(f'L{l}H{j} {nm}',' '.join(f'{x:.2f}' for x in e))
```
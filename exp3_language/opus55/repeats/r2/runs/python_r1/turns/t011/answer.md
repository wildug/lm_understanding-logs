```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
T=insp(np.vstack([rd('W_v',0,1),rd('W_v',0,5)]),28)
def idcos(A): return np.trace(A)/(np.linalg.norm(A)*np.sqrt(A.shape[0]))
OVs={j:ov(0,j) for j in range(6)}
rows=[]
for l in [1,2,3]:
    for j in range(6):
        QK=rd('W_q',l,j).T@rd('W_k',l,j)
        same=T.T@QK@T
        r=[f'same {idcos(same):+.2f}']
        for p in [1,5,2,3]:
            A=T.T@QK@OVs[p]@T   # query token vs key's L0Hp-moved token
            B=T.T@OVs[p].T@QK@T # query's L0Hp token vs key token
            r.append(f'ind{p} {idcos(A):+.2f} rev{p} {idcos(B):+.2f}')
        rows.append(f'L{l}H{j} '+' '.join(r))
print('\n'.join(rows))
```
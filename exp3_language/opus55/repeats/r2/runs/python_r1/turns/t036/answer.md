```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
P=insp(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4)]),20)
out=[]
for l in range(4):
    r=[]
    for j in range(6):
        V=rd('W_v',l,j)
        r.append(f'{np.linalg.norm(V@P)**2/np.linalg.norm(V)**2/(20/384):.1f}')
    out.append(f'L{l} V-on-P (x baseline): '+' '.join(r))
print('\n'.join(out))
```
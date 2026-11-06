```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
def outsp(M,k): return np.linalg.svd(M,full_matrices=False)[0][:,:k]
T=insp(np.vstack([rd('W_v',0,j) for j in [1,2,3,5]]),27)
for j in [1,2,3,5]:
    O=outsp(ov(0,j),20)
    c=np.linalg.svd(T.T@O,compute_uv=False)
    print(f'o{j} vs T cos',' '.join(f'{x:.2f}' for x in c[:8]))
O1=outsp(ov(0,1),20);O5=outsp(ov(0,5),20)
print('o1 vs o5',' '.join(f'{x:.2f}' for x in np.linalg.svd(O1.T@O5,compute_uv=False)[:10]))
# induction composites eigen-based test for L2H1,L3H1,L3H5: eigenvalues of T^T QK OV5 T
for (l,j) in [(2,1),(3,1),(3,5),(3,0),(2,2)]:
    A=T.T@(rd('W_q',l,j).T@rd('W_k',l,j))@ov(0,5)@T
    e=np.linalg.eigvals(A); e=e[np.argsort(-e.real)]
    print(f'L{l}H{j} ind5 eig real top',' '.join(f'{x.real:.2f}' for x in e[:5]),'bottom',' '.join(f'{x.real:.2f}' for x in e[-3:]),f'pos/neg sum {e.real[e.real>0].sum():.2f}/{e.real[e.real<0].sum():.2f}')
```
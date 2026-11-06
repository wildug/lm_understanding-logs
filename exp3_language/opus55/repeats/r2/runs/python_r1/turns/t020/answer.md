```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
def outsp(M,k): return np.linalg.svd(M,full_matrices=False)[0][:,:k]
P=insp(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5)]),16)
T=insp(np.vstack([rd('W_v',0,j) for j in [1,2,3,5]]),27)
S={'P':P,'T':T,'avg':outsp(np.hstack([ov(0,4),ov(0,0)]),3)}
for j in range(6): S[f'o{j}']=outsp(ov(0,j),27 if j in (1,2,5) else 6)
fc=W['W_fc.0']*W['ln2_w.0']
tot=np.linalg.norm(fc)**2
print('MLP0 input energy fractions:',' '.join(f'{k}:{np.linalg.norm(fc@B)**2/tot:.3f}(base {B.shape[1]/384:.3f})' for k,B in S.items()))
fc1=W['W_fc.1']*W['ln2_w.1']; tot1=np.linalg.norm(fc1)**2
print('MLP1 input energy fractions:',' '.join(f'{k}:{np.linalg.norm(fc1@B)**2/tot1:.3f}' for k,B in S.items()))
```
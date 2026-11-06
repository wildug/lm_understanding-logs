```python
import numpy as np
U,S,Vt=np.linalg.svd(W['W_proj.3'],full_matrices=False)
P=U[:,:44]
def OVh(l,j):
    s=slice(64*j,64*j+64); d=W[f'ln1_w.{l}']; return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*d)
writers={'proj3':W['W_proj.3'],'proj2':W['W_proj.2'],'proj1':W['W_proj.1'],'proj0':W['W_proj.0']}
for j in range(6): writers[f'L3H{j}']=OVh(3,j)
for j in range(6): writers[f'L2H{j}']=OVh(2,j)
writers['L0H2']=OVh(0,2)
np.set_printoptions(linewidth=250)
for k,M in writers.items():
    e=np.linalg.norm(P.T@M,axis=1)**2/ (np.linalg.norm(M)**2/384)
    print(f'{k:6s}',' '.join(f'{x:4.1f}' for x in e))
print('proj3 sv',' '.join(f'{x:4.1f}' for x in S[:44]))
```
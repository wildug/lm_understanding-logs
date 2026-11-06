```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
T=insp(np.vstack([rd('W_v',0,j) for j in [1,2,3,5]]),27)
O5=ov(0,5); O1=ov(0,1)
for (l,j) in [(3,5),(2,1),(3,1),(3,0),(3,4)]:
    A=rd('W_q',l,j).T@rd('W_k',l,j)
    blocks={'cur>cur':T.T@A@T,'cur>prev5':T.T@A@O5@T,'prev5>prev5':T.T@O5.T@A@O5@T,'prev5>cur':T.T@O5.T@A@T,'cur>prev1':T.T@A@O1@T}
    r=[]
    for k,B in blocks.items():
        e=np.linalg.eigvalsh((B+B.T)/2)
        r.append(f'{k}: tr{np.trace(B):+.2f} max{e[-1]:.2f} min{e[0]:.2f}')
    print(f'L{l}H{j} '+' | '.join(r))
```
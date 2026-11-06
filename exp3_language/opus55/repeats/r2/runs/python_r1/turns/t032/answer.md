```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
P=insp(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4)]),20)
T=insp(np.vstack([rd('W_v',0,j) for j in [1,2,3,5]]),27)
T=np.linalg.qr(T-P@(P.T@T))[0]
X=np.linalg.svd((rd('W_q',0,0).T@rd('W_k',0,0))@T,full_matrices=False)[2][0]
Y=np.linalg.svd((W['W_fc.0']*W['ln2_w.0'])@T,full_matrices=False)[2][0]
O5=ov(0,5)
for (l,j) in [(1,0),(1,1),(1,2),(1,3),(1,4),(1,5),(2,1),(2,2),(3,1),(3,5),(3,0)]:
    A=rd('W_q',l,j).T@rd('W_k',l,j)
    S=T.T@A@T; S=(S+S.T)/2
    I=T.T@A@O5@T; I=(I+I.T)/2
    ev=np.linalg.eigvalsh(S)
    print(f'L{l}H{j} same: X {X@S@X:+.2f} Y {Y@S@Y:+.2f} mean {np.trace(S)/27:+.2f} [min {ev[0]:+.2f} max {ev[-1]:+.2f}] | ind: X {X@I@X:+.2f} Y {Y@I@Y:+.2f} mean {np.trace(I)/27:+.2f}')
```
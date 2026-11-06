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
fcT=(W['W_fc.0']*W['ln2_w.0'])@T
Y=np.linalg.svd(fcT,full_matrices=False)[2][0]   # MLP0 top token dir
print('X.Y',round(abs(X@Y),2))
O5=ov(0,5)
for (l,j) in [(2,1),(3,1),(3,5)]:
    A=rd('W_q',l,j).T@rd('W_k',l,j)
    B=T.T@A@O5@T; S=(B+B.T)/2
    ev=np.linalg.eigvalsh(S)
    print(f'L{l}H{j} ind-match: X {X@S@X:+.3f}  Y {Y@S@Y:+.3f}  mean {np.trace(S)/27:+.3f}  max {ev[-1]:.3f} min {ev[0]:.3f}')
# also prev-token heads: how strongly V copies X vs avg
for j in [1,5]:
    V=rd('W_v',0,j)@T
    print(f'L0H{j} V gain X {np.linalg.norm(V@X):.3f} Y {np.linalg.norm(V@Y):.3f} mean {np.linalg.norm(V)/np.sqrt(27):.3f}')
```
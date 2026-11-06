```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
P=insp(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4)]),20)
T=insp(np.vstack([rd('W_v',0,j) for j in [1,2,3,5]]),27)
T=np.linalg.qr(T-P@(P.T@T))[0]
X=np.linalg.svd((rd('W_q',0,0).T@rd('W_k',0,0))@T,full_matrices=False)[2][0]
Y=np.linalg.svd((W['W_fc.0']*W['ln2_w.0'])@T,full_matrices=False)[2][0]
mins={}
for (l,j) in [(1,0),(1,1),(1,2),(1,3),(1,4),(1,5),(2,2),(2,1)]:
    A=rd('W_q',l,j).T@rd('W_k',l,j); S=T.T@A@T; S=(S+S.T)/2
    w,v=np.linalg.eigh(S); mins[(l,j)]=v[:,0]
    print(f'L{l}H{j} min eig {w[0]:+.2f} next {w[1]:+.2f} | cos(min,X) {abs(v[:,0]@X):.2f} cos(min,Y) {abs(v[:,0]@Y):.2f}')
K=list(mins); M=np.array([mins[k] for k in K])
print(np.round(np.abs(M@M.T),2))
```
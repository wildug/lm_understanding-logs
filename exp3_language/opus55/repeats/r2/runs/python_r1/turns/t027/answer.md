```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
P=insp(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4)]),20)
T=insp(np.vstack([rd('W_v',0,j) for j in [1,2,3,5]]),27)
T=np.linalg.qr(T-P@(P.T@T))[0]
O5=ov(0,5)
def ind(l,j): A=rd('W_q',l,j).T@rd('W_k',l,j); return T.T@A@O5@T
B1,B2,B3=ind(2,1),ind(3,1),ind(3,5)
def offdiag(M):
    d=np.abs(np.diag(M)); return np.linalg.norm(M-np.diag(np.diag(M)))/np.linalg.norm(M)
# generalized eigen of nonsymmetric forms: want B_k = G D_k H^T ; use B1^{-1}B2
w,V=np.linalg.eig(np.linalg.solve(B1,B2))
print('eig real/imag max',np.round(np.abs(w.imag).max(),3), 'eig vals',np.round(np.sort(w.real),2))
V=np.real(V); 
U=np.linalg.inv(V).T   # left
for nm,B in [('B1',B1),('B2',B2),('B3',B3)]:
    M=U.T@B@V  # hmm: if B=G D H^T then with V cols = H^{-T}? test diag
    print(nm,'offdiag frac (U^T B V)',round(offdiag(np.linalg.inv(V)@np.linalg.solve(B1,B) @V if nm!='B1' else np.eye(27)),3))
# better test: transform all by same basis: M_k = V^{-1} B1^{-1} B_k V should be diagonal
Vi=np.linalg.inv(V)
print('B3 test offdiag',round(offdiag(Vi@np.linalg.solve(B1,B3)@V),3))
rng=np.random.default_rng(0); R=rng.normal(size=(27,27))
print('random baseline offdiag',round(offdiag(Vi@np.linalg.solve(B1,R)@V),3))
```
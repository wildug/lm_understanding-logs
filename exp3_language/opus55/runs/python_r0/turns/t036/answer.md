```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
lb=W['ln1_b.0']
D4=svd(W['W_o.0'][:,4*64:5*64]@g('W_v.0',4))[2][:4].T
B=np.linalg.qr(np.hstack([P,lb[:,None],D4]))[0]
Pc=np.eye(384)-B@B.T
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
_,S2,Vt2=svd(Vs@Pc); T=Vt2[:27].T
print('V15 sv',np.round(S2[:28],2))
for j in [0,2,3]:
    M=g('W_q.0',j).T@g('W_k.0',j)
    u,s,vt=svd(P.T@M@T)   # query P, key T
    v=vt[0]
    u2,s2,vt2=svd(T.T@M@T)
    print(f'L0H{j} PT key dir energy by T-rank:',np.round(v**2,2), ' last4 %.2f last6 %.2f'%((v[-4:]**2).sum(),(v[-6:]**2).sum()))
    print(f'      TT key dir:',' last4 %.2f last6 %.2f'%((vt2[0][-4:]**2).sum(),(vt2[0][-6:]**2).sum()),' TT q dir last4 %.2f'%((u2[:,0][-4:]**2).sum()))
print('expected for random direction: last4 %.2f'%(4/27))
```
<invoke name="x">
</invoke>
```python
import numpy as np
d=384;H=6;hd=64
def sl(j): return slice(j*hd,(j+1)*hd)
def QKM(l,j):
    D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][sl(j)]@D).T@(W[f'W_k.{l}'][sl(j)]@D)/np.sqrt(hd)
def planes(l,j,k):
    ev,V=np.linalg.eig(QKM(l,j))
    o=np.argsort(-np.abs(ev))[:k];V=V[:,o]
    return np.linalg.qr(np.hstack([V.real,V.imag]))[0]
def frac(P,l,j):
    M=QKM(l,j);n=np.linalg.norm(M)**2
    return np.linalg.norm(P.T@M)**2/n, np.linalg.norm(M@P)**2/n
P_top=np.linalg.qr(np.hstack([planes(0,1,2),planes(0,5,2)]))[0]
print("top-plane subspace dim",P_top.shape[1],"baseline",P_top.shape[1]/384)
P_wide=np.linalg.qr(np.hstack([planes(0,1,8),planes(0,5,12),planes(0,3,4)]))[0]
print("wide subspace dim",P_wide.shape[1],"baseline",P_wide.shape[1]/384)
for name,P in [("top",P_top),("wide",P_wide)]:
    print("==",name)
    for l in range(0,4):
        print(f" L{l} query",[round(frac(P,l,j)[0],3) for j in range(H)]," key",[round(frac(P,l,j)[1],3) for j in range(H)])
# how do W_v of L0 heads and W_fc.0 read this subspace (fraction of row energy)
D=np.diag(W['ln1_w.0'])
for j in range(H):
    v=W['W_v.0'][sl(j)]@D
    print("L0H",j,"V reads P_wide frac",round(np.linalg.norm(v@P_wide)**2/np.linalg.norm(v)**2,3),"P_top",round(np.linalg.norm(v@P_top)**2/np.linalg.norm(v)**2,3))
f=W['W_fc.0']@np.diag(W['ln2_w.0'])
print("MLP0 fc reads P_wide",round(np.linalg.norm(f@P_wide)**2/np.linalg.norm(f)**2,3),"P_top",round(np.linalg.norm(f@P_top)**2/np.linalg.norm(f)**2,3))
```
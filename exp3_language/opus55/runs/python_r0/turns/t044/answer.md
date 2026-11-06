```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
lw0=W['ln1_w.0']
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
Pc=np.eye(384)-P@P.T
_,S2,Vt2=svd(Vs@Pc); T=Vt2[:27].T
Er=T/lw0[:,None]
Wf=W['W_fc.0']*W['ln2_w.0']
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
A5=Wf@OVh(5)@T; A1=Wf@OVh(1)@T; B=Wf@Er
M0=g('W_q.0',0).T@g('W_k.0',0); v0=svd(P.T@M0@T)[2][0]
nA=np.linalg.norm(A5,axis=1); nB=np.linalg.norm(B,axis=1); n1=np.linalg.norm(A1,axis=1)
print('B (current-token functional) norm quantiles',np.round(np.quantile(nB,[0.5,0.7,0.9,0.99]),2))
sel=(nA>1.5)
ca=A5[sel]@v0/nA[sel]; cb=B[sel]@v0/nB[sel]; c1=A1[sel]@v0/n1[sel]
print('strong neurons',sel.sum())
H,xe,ye=np.histogram2d(ca,cb,bins=[[-1,-0.5,-0.25,0.25,0.5,1]]*2)
print('rows: cos(prev,v0) bins [-1,-.5,-.25,.25,.5,1]; cols: cos(cur,v0) same bins\n',H.astype(int))
H2,_,_=np.histogram2d(ca,c1,bins=[[-1,-0.5,-0.25,0.25,0.5,1]]*2)
print('rows: cos(prev,v0); cols: cos(2back,v0)\n',H2.astype(int))
# null via random direction
rng=np.random.default_rng(1); r=rng.normal(size=27); r/=np.linalg.norm(r)
Hn,_,_=np.histogram2d(A5[sel]@r/nA[sel],B[sel]@r/nB[sel],bins=[[-1,-0.5,-0.25,0.25,0.5,1]]*2); print('null random dir prev x cur\n',Hn.astype(int))
```
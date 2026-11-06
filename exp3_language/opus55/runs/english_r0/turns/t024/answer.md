```python
import numpy as np
from sklearn.cluster import KMeans
hd=64
w0=W['ln1_w.0']
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def sub(M,k):
    U,S,Vt=np.linalg.svd(M); return Vt[:k].T
s2=slice(128,192)
P=np.linalg.svd(np.hstack([sub(W['W_q.0'][s2]*w0,24),sub(W['W_k.0'][s2]*w0,24)]))[0][:,:24]
T=sub(OV(0,2),30)
Tp=T-P@(P.T@T); Uq,Sq,_=np.linalg.svd(Tp); print(np.round(Sq,2)); Tp=Uq[:,:(Sq>0.5).sum()]
F=W['W_fc.0']*W['ln2_w.0']
X=F@Tp   # neurons in token coords
nr=np.linalg.norm(X,axis=1); nf=np.linalg.norm(F,axis=1)
print('neuron norm in Tp: quantiles',np.round(np.quantile(nr,[0.1,0.5,0.9,0.99]),2),'full',np.round(np.quantile(nf,[0.1,0.5,0.9]),2))
sel=nr>np.quantile(nr,0.5)
Xn=X[sel]/nr[sel,None]
G=Xn@Xn.T
# count near-duplicate directions
print('frac pairs cos>0.9',(G>0.9).mean())
for k in [10,16,20,24,28,32,40]:
    km=KMeans(k,n_init=5,random_state=0).fit(Xn)
    print(k,round(float(km.inertia_),1))
```
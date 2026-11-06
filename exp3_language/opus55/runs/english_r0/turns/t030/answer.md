```python
import numpy as np
hd=64
w0=W['ln1_w.0']
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def sub(M,k):
    U,S,Vt=np.linalg.svd(M); return Vt[:k].T
s2=slice(128,192)
P=np.linalg.svd(np.hstack([sub(W['W_q.0'][s2]*w0,24),sub(W['W_k.0'][s2]*w0,24)]))[0][:,:24]
O2=OV(0,2)
T=sub(O2,30)
Tp=T-P@(P.T@T); Uq,Sq,_=np.linalg.svd(Tp); Tp=Uq[:,:(Sq>0.5).sum()]
F=W['W_fc.0']*W['ln2_w.0']
nf=np.linalg.norm(F,axis=1)
A=F@Tp; B=(F@O2)@Tp
na=np.linalg.norm(A,axis=1); nb=np.linalg.norm(B,axis=1)
cos=(A*B).sum(1)/(na*nb+1e-9)
act=nf>1.5
print('active cos quantiles',np.round(np.quantile(cos[act],[0.05,0.25,0.5,0.75,0.95]),2))
print('inactive cos quantiles',np.round(np.quantile(cos[~act],[0.05,0.25,0.5,0.75,0.95]),2))
print('active na nb quantiles',np.round(np.quantile(na[act],[0.1,0.5,0.9]),2),np.round(np.quantile(nb[act],[0.1,0.5,0.9]),2))
idx=np.where(act)[0][np.argsort(-cos[act])][:15]
print('top repeat-like neurons cos',np.round(cos[idx],2),'na',np.round(na[idx],2),'nb',np.round(nb[idx],2))
idx2=np.where(act)[0][np.argsort(cos[act])][:15]
print('most anti',np.round(cos[idx2],2),'na',np.round(na[idx2],2),'nb',np.round(nb[idx2],2))
```
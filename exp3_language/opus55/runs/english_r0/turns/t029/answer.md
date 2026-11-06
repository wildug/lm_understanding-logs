```python
import numpy as np
F=W['W_fc.0']*W['ln2_w.0']
nf=np.linalg.norm(F,axis=1); sel=np.where(nf>1.5)[0]
X=F[sel]/nf[sel,None]
G=X@X.T; np.fill_diagonal(G,-1)
mx=G.max(1)
print('n',len(sel),'max cos quantiles',np.round(np.quantile(mx,[0.1,0.25,0.5,0.75,0.9]),2))
print('pairs >0.8',(G>0.8).sum()/2,' >0.7',(G>0.7).sum()/2,' >0.6',(G>0.6).sum()/2)
# neuron output side similarity
Pj=W['W_proj.0'][:,sel].T; Pj=Pj/np.linalg.norm(Pj,axis=1,keepdims=True)
Go=Pj@Pj.T; np.fill_diagonal(Go,-1)
print('out max cos q',np.round(np.quantile(Go.max(1),[0.1,0.5,0.9]),2))
# eigen of gram of active neuron inputs
s=np.linalg.svd(F[sel],compute_uv=False); print(np.round(s[:40],2))
```
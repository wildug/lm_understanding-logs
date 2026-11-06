```python
import numpy as np
import scipy.cluster.hierarchy as sch
F=W['W_fc.0']*W['ln2_w.0']
nf=np.linalg.norm(F,axis=1)
for thr in [1.0,1.5,2.0]:
    sel=np.where(nf>thr)[0]
    X=F[sel]/nf[sel,None]
    Z=sch.linkage(X,'average',metric='cosine')
    for c in [0.1,0.2,0.3,0.4]:
        lab=sch.fcluster(Z,c,'distance')
        print(thr,len(sel),'cut',c,'clusters',lab.max())
# same for later MLPs: active neuron counts
for l in range(4):
    F2=W[f'W_fc.{l}']; P2=W[f'W_proj.{l}']
    a=np.linalg.norm(F2,axis=1); b=np.linalg.norm(P2,axis=0)
    print(l,'fc norm q',np.round(np.quantile(a,[0.05,0.5,0.95]),2),'proj col norm q',np.round(np.quantile(b,[0.05,0.25,0.5,0.75,0.95]),2),'count proj>0.5',(b>0.5).sum())
```
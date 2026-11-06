```python
import numpy as np
fc=W['W_fc.0']*W['ln2_w.0']; pj=W['W_proj.0']
cn=np.linalg.norm(pj,axis=0); alive=np.where(cn>0.5)[0]; print('alive',len(alive))
F=fc[alive]; Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
C=Fn@Fn.T
# count near-duplicate groups
from scipy.cluster.hierarchy import linkage,fcluster
Z=linkage(Fn,method='average',metric='cosine')
for t in [0.2,0.3,0.4,0.5,0.6]:
    lab=fcluster(Z,t,criterion='distance'); sizes=np.bincount(lab)[1:]
    print('cos-dist thr',t,'n clusters',len(sizes),'sizes>=3:',sorted(sizes[sizes>=3].tolist(),reverse=True)[:40])
# distribution of max cosine to other neurons
np.fill_diagonal(C,0); print('max cos pct', np.percentile(C.max(1),[10,25,50,75,90]).round(2))
```
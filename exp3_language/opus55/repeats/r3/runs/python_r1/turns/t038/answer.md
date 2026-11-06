```python
import numpy as np
fc=W['W_fc.0']*W['ln2_w.0']; pj=W['W_proj.0']
for d in [146,273,123,307,21]:
    col=pj[d]
    big=np.where(np.abs(col)>0.35)[0]
    print('dim',d,'n neurons |w|>0.35:',len(big))
sel=np.where((np.abs(pj[146])>0.35)|(np.abs(pj[273])>0.3)|(np.abs(pj[123])>0.5))[0]
Fn=fc[sel]/np.linalg.norm(fc[sel],axis=1,keepdims=True)
C=Fn@Fn.T
from scipy.cluster.hierarchy import linkage,fcluster
lab=fcluster(linkage(Fn,'average',metric='cosine'),0.5,criterion='distance')
for c in np.unique(lab):
    m=sel[lab==c]
    print('cluster',c,'n',len(m),'neurons',m[:10].tolist(),'mean out on [146,273,123,307,21]',pj[[146,273,123,307,21]][:,m].mean(1).round(2).tolist(),'mean fc norm',round(float(np.linalg.norm(fc[m],axis=1).mean()),2))
```
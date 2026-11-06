```python
import numpy as np
from sklearn.decomposition import FastICA
from scipy.stats import kurtosis, skew
np.set_printoptions(precision=2, suppress=True, linewidth=220)
P=W['W_proj.3']; O=W['W_o.3']
rn=np.linalg.norm(P,axis=1); ro=np.linalg.norm(O,axis=1)
bad=set(np.argsort(-rn)[:6])|set(np.argsort(-ro)[:6])
keep=np.array([i for i in range(384) if i not in bad])
Uk,sk,_=np.linalg.svd(P[keep])
for nd in [24,27,30,34]:
    L=Uk[:,:nd]
    X=(L.T@P[keep]).T   # neurons x nd
    for nc in [nd]:
        ica=FastICA(n_components=nc,random_state=0,max_iter=3000,whiten='unit-variance')
        S=ica.fit_transform(X)
        k=kurtosis(S,axis=0); sk_=skew(S,axis=0)
        o=np.argsort(-k)
        print(nd,'kurt sorted', k[o].round(1))
        print('   skew', sk_[o].round(1))
```
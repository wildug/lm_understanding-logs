```python
import numpy as np
from sklearn.decomposition import FastICA
Up,Sp,_=np.linalg.svd(W['W_proj.3'])
L=Up[:,:28]
V=(W['W_proj.3'].T@L)   # 1536 x 28 neuron output vectors in logit subspace
print('neuron out norms q',np.round(np.quantile(np.linalg.norm(V,axis=1),[0.1,0.5,0.9]),2))
from scipy.stats import kurtosis, skew
for seed in [0,1]:
    ica=FastICA(n_components=28,whiten='unit-variance',random_state=seed,max_iter=2000,tol=1e-5)
    S=ica.fit_transform(V)   # 1536 x 28 sources
    k=kurtosis(S,axis=0); sk=skew(S,axis=0)
    o=np.argsort(-k)
    print(seed,'kurtosis',np.round(k[o],1))
    print('  skew',np.round(sk[o],1))
```
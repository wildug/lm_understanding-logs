```python
import numpy as np
from sklearn.decomposition import FastICA
np.set_printoptions(precision=2, suppress=True, linewidth=250)
mass=[21,99,58,39,184,383,5,219]
A=W['W_proj.3'].copy(); A[mass]=0
Ur,Sr,_=np.linalg.svd(A,full_matrices=False)
k=27
R=Ur[:,:k]
X=(R.T@W['W_proj.3']).T   # 1536 x k neuron output vectors in readout coords
print('neuron out norms pct', np.percentile(np.linalg.norm(X,axis=1),[10,50,90,99]).round(2))
ica=FastICA(n_components=k, whiten='unit-variance', max_iter=2000, random_state=0)
Sx=ica.fit_transform(X)   # 1536 x k sources
from scipy.stats import kurtosis
ku=kurtosis(Sx,axis=0)
print('kurtosis of ICA sources', np.sort(ku)[::-1].round(1))
# also for random rotation baseline
Q,_=np.linalg.qr(np.random.default_rng(0).normal(size=(k,k)))
print('kurtosis random rotation', np.sort(kurtosis(X@Q,axis=0))[::-1].round(1))
print('kurtosis of SVD coords', kurtosis(X,axis=0).round(1))
```
```python
import numpy as np
from sklearn.decomposition import FastICA
U,S,Vt=np.linalg.svd(W['W_proj.3'],full_matrices=False)
for k in [24,28,30]:
    L=U[:,:k]
    X=(L.T@W['W_proj.3']).T   # 1536 x k neuron output vectors
    res=[]
    for seed in range(3):
        ica=FastICA(n_components=k,whiten='unit-variance',random_state=seed,max_iter=2000,tol=1e-5)
        Sx=ica.fit_transform(X)
        kur=((Sx-Sx.mean(0))**4).mean(0)/((Sx-Sx.mean(0))**2).mean(0)**2-3
        res.append(np.sort(kur)[::-1])
    print('k',k)
    for r in res: print('   kurtosis sorted',np.round(r,1))
# also raw kurtosis of the projections onto singular directions for reference
L=U[:,:30]; X=(L.T@W['W_proj.3']).T
kur=((X-X.mean(0))**4).mean(0)/((X-X.mean(0))**2).mean(0)**2-3
print('svd-basis kurtosis',np.round(kur,1))
```
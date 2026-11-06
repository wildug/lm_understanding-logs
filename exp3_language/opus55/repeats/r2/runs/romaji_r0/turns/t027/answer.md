```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
rn=np.linalg.norm(W['W_proj.3'],axis=1); order=np.argsort(-rn); rem=order[:40]
A=W['W_proj.3'].copy(); A[rem]=0
Ua,Sa,_=np.linalg.svd(A,full_matrices=False)
P3=W['W_proj.3']
coef=Ua[:,:30].T@A   # 30 x 1536 components of neuron outputs along readout dirs
M=P3[rem[:12]]       # 12 x 1536 massive-coord writes
# multiple correlation R^2 of each readout-dir coefficient regressed on the 12 massive-coord writes
X=np.vstack([M,np.ones(1536)]).T
for i in range(30):
    y=coef[i]; beta,*_=np.linalg.lstsq(X,y,rcond=None); r2=1-np.var(y-X@beta)/np.var(y)
    # kurtosis/sparsity
    from scipy.stats import kurtosis
    print(i, Sa[i].round(1), 'R2 vs massive writes %.2f'%r2, 'kurt %.1f'%kurtosis(y))
# also check: activity of fc3 inputs - neurons writing weak dirs: their W_fc.3 rows read what?
```
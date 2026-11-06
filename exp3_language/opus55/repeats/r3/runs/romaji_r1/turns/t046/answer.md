```python
import numpy as np
from sklearn.decomposition import FastICA
from scipy.stats import kurtosis
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
cols=[]
for a in range(6):
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    u,s,_=np.linalg.svd(OV); cols.append(u[:,s>0.2])
C=np.linalg.qr(np.hstack(cols))[0]
T=np.linalg.svd(Fc-Fc@C@C.T,full_matrices=False)[2][:25].T
A=Fc@T   # 1536 x 25 neuron weights on current token
print('kurtosis of raw coords', np.round(kurtosis(A,axis=0),1))
ica=FastICA(n_components=25,random_state=0,max_iter=2000,whiten='unit-variance')
S=ica.fit_transform(A)   # 1536 x 25 sources
k=kurtosis(S,axis=0)
print('ICA source kurtosis', np.round(np.sort(k)[::-1],1))
# skewness
from scipy.stats import skew
print('ICA source skew', np.round(np.sort(skew(S,axis=0))[::-1],1))
```
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
from sklearn.decomposition import FastICA
from scipy.stats import kurtosis, skew
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Wfc=W['W_fc.0']*W['ln2_w.0']
outs=[]
for j in range(6):
    q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(o@v)
    r=int((s>0.05*s[0]).sum()); outs.append(u[:,:r])
O=np.linalg.svd(np.hstack(outs),full_matrices=False)[0]
Qc=np.eye(384)-O@O.T
u,s,vt=np.linalg.svd(Wfc@Qc)
for K in [22,24,26,28,30]:
    F=vt[:K].T; C=Wfc@F
    ica=FastICA(n_components=K, random_state=0, max_iter=3000, whiten='unit-variance')
    Z=ica.fit_transform(C)
    ku=kurtosis(Z,axis=0); sk=skew(Z,axis=0)
    print(K, "kurtosis sorted:", np.sort(ku)[::-1].round(0))
```
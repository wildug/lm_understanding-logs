```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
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
F=vt[:26].T
C=Wfc@F   # 1536 x 26 token-space weights
tot=np.linalg.norm(Wfc,axis=1); tok=np.linalg.norm(C,axis=1)
print("fraction of neuron weight norm in token space: quantiles", np.quantile(tok/tot,[.1,.25,.5,.75,.9]))
Cn=C/np.linalg.norm(C,axis=1,keepdims=True)
S=Cn@Cn.T; np.fill_diagonal(S,-1)
nn=S.max(1)
print("nearest-neighbor cosine quantiles", np.quantile(nn,[.1,.25,.5,.75,.9,.99]))
# compare with random gaussian baseline in 26 dims with same count
R=np.random.randn(1536,26); R/=np.linalg.norm(R,axis=1,keepdims=True); SR=R@R.T; np.fill_diagonal(SR,-1)
print("random baseline NN cos quantiles", np.quantile(SR.max(1),[.1,.25,.5,.75,.9,.99]))
# kurtosis of projections onto ICA-like directions: try sklearn FastICA on C (neurons as samples)
from sklearn.decomposition import FastICA
ica=FastICA(n_components=26, random_state=0, max_iter=2000, whiten='unit-variance')
Z=ica.fit_transform(C)
from scipy.stats import kurtosis, skew
print("ICA component kurtosis:", np.sort(kurtosis(Z,axis=0))[::-1].round(1))
print("ICA component skew:", np.sort(np.abs(skew(Z,axis=0)))[::-1].round(1))
```
```python
import numpy as np
from sklearn.decomposition import FastICA
from scipy.stats import skew
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
cols=[]
for a in range(6):
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    u,s,_=np.linalg.svd(OV); cols.append(u[:,s>0.2])
C=np.linalg.qr(np.hstack(cols))[0]
T=np.linalg.svd(Fc-Fc@C@C.T,full_matrices=False)[2][:25].T
A=Fc@T
ica=FastICA(n_components=25,random_state=0,max_iter=3000,whiten='unit-variance')
S=ica.fit_transform(A); U=ica.components_
sg=np.sign(skew(S,axis=0)); U=U*sg[:,None]
Un=U/np.linalg.norm(U,axis=1,keepdims=True)
E=T@Un.T
np.set_printoptions(linewidth=220,precision=2,suppress=True)
R=Fc@E   # neuron responses to each token (cur)
Rc_=R-R.mean(1,keepdims=True)   # remove common-to-all-token component per neuron
G=np.corrcoef(Rc_.T)
ev,evec=np.linalg.eigh(G)
print('eig of token-role corr (desc)', np.round(ev[::-1][:8],2))
print('PC1 loadings', np.round(evec[:,-1],2))
print('PC2 loadings', np.round(evec[:,-2],2))
# also using prev-token path: responses to prev token
OV3=W['W_o.0'][:,192:256]@(W['W_v.0'][192:256]*w0)
Rp=Fc@OV3@E; Rp_=Rp-Rp.mean(1,keepdims=True)
Gp=np.corrcoef(Rp_.T); evp,evecp=np.linalg.eigh(Gp)
print('prev-path eig', np.round(evp[::-1][:8],2))
print('prev PC1', np.round(evecp[:,-1],2))
import scipy.cluster.hierarchy as h
Z=h.linkage(Rc_.T,'average',metric='correlation')
print(h.fcluster(Z,2,'maxclust'))
print(h.fcluster(Z,4,'maxclust'))
```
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
OV3=W['W_o.0'][:,192:256]@(W['W_v.0'][192:256]*w0)
A=Fc@T; Bp=Fc@OV3@T
ica=FastICA(n_components=25,random_state=0,max_iter=3000,whiten='unit-variance')
S=ica.fit_transform(A); U=ica.components_
sg=np.sign(skew(S,axis=0)); U=U*sg[:,None]
Rc=A@U.T; Rp=Bp@U.T
Rcz=(Rc-Rc.mean(0))/Rc.std(0); Rpz=(Rp-Rp.mean(0))/Rp.std(0)
# check how prev-token path represents tokens: Gram of OV3 images of token dirs vs Gram in T
E=np.linalg.pinv(U).T  # alternative: embedding-like vectors
Pimg=(OV3@T)@U.T   # 384x25? -> images of token dirs (columns)
G1=np.corrcoef(Rcz.T); 
Corr=(Rcz.T@Rpz)/len(Rcz)
np.set_printoptions(linewidth=220,precision=1,suppress=True)
print('corr cur(k) vs prev(k) diag:', np.round(np.diag(Corr),2))
print('mean offdiag |corr|', np.round(np.abs(Corr-np.diag(np.diag(Corr))).mean(),3))
# how many neurons are strong bigram detectors
mc=Rcz.max(1); mp=Rpz.max(1)
sel=(mc>4)&(mp>3)
print('n strong bigram neurons', sel.sum())
tab=np.zeros((25,25))
for n in np.where(sel)[0]:
    tab[Rpz[n].argmax(), Rcz[n].argmax()]+=1
print('fraction on diagonal (prev==cur):', tab.trace()/tab.sum())
print((tab).astype(int))
```
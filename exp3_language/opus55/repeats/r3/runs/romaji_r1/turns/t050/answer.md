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
E=T@Un.T   # residual token directions (384x25)
np.set_printoptions(linewidth=220,precision=2,suppress=True)
OV5=W['W_o.0'][:,320:384]@(W['W_v.0'][320:384]*w0)
Y=OV5@E
Yc=Y-Y.mean(1,keepdims=True)
# project onto top output dirs of OV5
u5,s5,_=np.linalg.svd(OV5)
print('H5 output coords (top 6 out dirs) per token:')
print(np.round((u5[:,:6].T@Y),2))
grp=[0,4,6,17,23]
Yn=Yc/np.linalg.norm(Yc,axis=0)
print('cos among group', np.round(Yn[:,grp].T@Yn[:,grp],2))
```
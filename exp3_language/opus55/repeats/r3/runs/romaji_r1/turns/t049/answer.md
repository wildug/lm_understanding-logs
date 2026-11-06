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
np.set_printoptions(linewidth=220,precision=2,suppress=True)
for a in range(6):
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    # response of head output to each token direction (as residual vector T u_k)
    resp=np.linalg.norm(OV@(T@Un.T),axis=0)
    print('L0H%d token copy strength'%a, np.round(resp,2))
# number of neurons detecting each token & mean abs response
Rc=A@U.T; Rcz=(Rc-Rc.mean(0))/Rc.std(0)
print('ndet>4', (Rcz>4).sum(0))
print('token dir norms in Fc reading', np.round(np.linalg.norm(A@Un.T,axis=0),1))
```
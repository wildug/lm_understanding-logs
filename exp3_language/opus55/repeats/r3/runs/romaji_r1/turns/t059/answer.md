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
np.set_printoptions(linewidth=250,precision=1,suppress=True)
M_all=np.zeros((25,))
for l in [1,2,3]:
    w=W[f'ln1_w.{l}']
    for h in range(6):
        s=slice(64*h,64*h+64)
        Q=W[f'W_q.{l}'][s]*w; K=W[f'W_k.{l}'][s]*w
        kresp=np.linalg.norm(Q.T@(K@E),axis=0)   # how strongly key-token k is scored
        qresp=np.linalg.norm(K.T@(Q@E),axis=0)
        z=(kresp-kresp.mean())/kresp.std()
        print(f'L{l}H{h} key-token salience z:', np.round(z,1))
```
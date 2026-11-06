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
allp=[]
for l in [1,2]:
    w=W[f'ln1_w.{l}']; b=W[f'ln1_b.{l}']
    for h in range(6):
        s=slice(64*h,64*h+64)
        K=W[f'W_k.{l}'][s]*w; qb=W[f'W_q.{l}'][s]@b
        kp=(K.T@qb/8)@E*19.6/np.sqrt(25)
        allp.append(kp)
        print(f'L{l}H{h}', np.round(kp,1))
allp=np.array(allp)
print('mean', np.round(allp.mean(0),1))
# also H3 copy strength and H5 avg per token for reference
OV3=W['W_o.0'][:,192:256]@(W['W_v.0'][192:256]*w0)
print('H3copy', np.round(np.linalg.norm(OV3@E,axis=0)*10,1))
```
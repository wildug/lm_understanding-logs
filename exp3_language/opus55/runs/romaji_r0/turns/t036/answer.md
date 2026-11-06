```python
import numpy as np
from sklearn.decomposition import FastICA
from scipy.stats import kurtosis
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
def orth(M,k):
    u,s,_=np.linalg.svd(M,full_matrices=False); return u[:,:k]
Wfc=W['W_fc.0']*W['ln2_w.0']
uq3,_,vk3=np.linalg.svd(QKl(0,3)); uq0,_,vk0=np.linalg.svd(QKl(0,0))
Pos=orth(np.hstack([uq3[:,:30],vk3[:30].T,uq0[:,:10],vk0[:10].T]),40)
O3=np.linalg.svd(OVl(0,3))[0][:,:30]; O0=np.linalg.svd(OVl(0,0))[0][:,:20]
F=orth(np.hstack([np.linalg.svd(OVl(0,j))[0][:,:2] for j in [1,2,4,5]]),3)
Excl=orth(np.hstack([Pos,O3,O0,F]),90)
Wr=Wfc-(Wfc@Excl)@Excl.T
_,sr,vr=np.linalg.svd(Wr,full_matrices=False)
T=vr[:34].T
X=Wfc@T
res={}
for nc,seed in [(24,0),(27,0),(30,0),(34,0),(30,1)]:
    Xr=X[:,:nc] if False else X
    ica=FastICA(n_components=nc,random_state=seed,max_iter=3000,whiten='unit-variance')
    S=ica.fit_transform(X)
    k=kurtosis(S,axis=0)
    # direction of each component in T coordinates: mixing matrix columns -> unmixing rows
    D=ica.components_   # nc x 34 (unmixing)
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    res[(nc,seed)]=(D,k,S)
    nact=[(np.abs(S[:,i])>5).sum() for i in range(nc)]
    print(nc,seed,'kurt>20:',(k>20).sum(),' kurt>10:',(k>10).sum(), ' n active (|s|>5):', sorted(nact,reverse=True))
# stability: match (30,0) with (30,1) and (34,0)
D1,k1,_=res[(30,0)]; D2,k2,_=res[(30,1)]; D3,k3,_=res[(34,0)]
C12=np.abs(D1@D2.T).max(1); C13=np.abs(D1@D3.T).max(1)
o=np.argsort(-k1)
print('kurt(30,0) sorted with best match cos to (30,1) and (34,0):')
print(np.c_[k1[o],C12[o],C13[o]].round(2).T)
```
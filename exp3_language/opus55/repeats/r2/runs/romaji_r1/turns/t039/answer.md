```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
from sklearn.decomposition import FastICA
from scipy.stats import skew
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Wfc=W['W_fc.0']*W['ln2_w.0']
outs=[]
for j in range(6):
    q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(o@v)
    r=int((s>0.2*s[0]).sum()); outs.append(u[:,:r])
O=np.linalg.svd(np.hstack(outs),full_matrices=False)[0]
Qc=np.eye(384)-O@O.T
u,s,vt=np.linalg.svd(Wfc@Qc)
K=27; F=vt[:K].T; C=Wfc@F
ica=FastICA(n_components=K, random_state=0, max_iter=5000, whiten='unit-variance')
Z=ica.fit_transform(C); A_=ica.mixing_
sk=skew(Z,axis=0); sgn=np.sign(sk)
G=np.linalg.inv(A_).T*sgn; E=F@G; E=E/np.linalg.norm(E,axis=0)
# subspaces
MA=[]
for j in [1,2,4,5]:
    q,k,v,o=H(0,j); uu,ss,vv=np.linalg.svd(o@v); MA.append(vv[:2]*ss[:2,None])
Apl=np.linalg.svd(np.vstack(MA))[2][:2].T
q3,k3,v3,o3=H(0,3); uq,sq,vq=np.linalg.svd(q3.T@k3)
P=np.linalg.qr(np.hstack([uq[:,:12],vq[:12].T]))[0]
T=np.linalg.svd(o3@v3)[2][:18].T
X0=np.linalg.svd(np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])*W['ln1_w.0'])[2][:60].T
print("idx   ", np.arange(K))
print("inA   ", np.linalg.norm(Apl.T@E,axis=0).round(2))
print("inP24 ", np.linalg.norm(P.T@E,axis=0).round(2))
print("inT18 ", np.linalg.norm(T.T@E,axis=0).round(2))
print("inX0  ", np.linalg.norm(X0.T@E,axis=0).round(2))
# also: the "dual" view — how much do layer-0 attention value/query/key read each token direction
for nm in ['W_q.0','W_k.0','W_v.0']:
    M=W[nm]*W['ln1_w.0']
    print(nm, "read strength", np.linalg.norm(M@E,axis=0).round(2))
```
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
Z=ica.fit_transform(C); A=ica.mixing_
sk=skew(Z,axis=0); sgn=np.sign(sk)
G=np.linalg.inv(A).T*sgn; E=F@G; E=E/np.linalg.norm(E,axis=0)
q3,k3,v3,o3=H(0,3); OV3=o3@v3
cur=Wfc@E; prv=Wfc@(OV3@E)
cur=cur-cur.mean(1,keepdims=True); prv=prv-prv.mean(1,keepdims=True)
cz=cur/cur.std(0); pz=prv/prv.std(0)
CC=np.corrcoef(np.hstack([cz,pz]).T)[:K,K:]   # corr(cur_a, prev_b)
print("diag corr(cur_t, prev_t):", np.diag(CC).round(2))
print("mean offdiag corr per token (as cur):", ((CC.sum(1)-np.diag(CC))/(K-1)).round(2))
# z-score of diag within row and column
zr=(np.diag(CC)-CC.mean(1))/CC.std(1); zc=(np.diag(CC)-CC.mean(0))/CC.std(0)
print("diag z within row:", zr.round(1)); print("diag z within col:", zc.round(1))
# OV3 gain per token, and cross-talk: does OV3 map token t's prev-feature to look like other tokens?
print("|OV3 E_t|:", np.linalg.norm(OV3@E,axis=0).round(2))
```
```python
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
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
CC=np.corrcoef(np.hstack([cz,pz]).T)[:K,K:]
print("idx            ", np.arange(K))
print("selfcorr x10   ", (10*np.diag(CC)).round(1))
print("|OV3E| x10     ", (10*np.linalg.norm(OV3@E,axis=0)).round(1))
print("nsel cur       ", (cz>2.5).sum(0)); print("nsel prev      ", (pz>2.5).sum(0))
print("ICA skew       ", sk.round(1))
b0=W['ln1_b.0']
for j in range(6):
    s_=slice(j*hd,(j+1)*hd); q,k,v,o=H(0,j)
    uu,ss,vv=np.linalg.svd(q.T@k)
    kd=vv[0]@E; z=(kd-kd.mean())/kd.std(); print(f"L0H{j} kdir z  ", z.round(1))
    r=k.T@(W['W_q.0'][s_]@b0); r=r@E; z=(r-r.mean())/r.std(); print(f"L0H{j} r z     ", z.round(1))
```
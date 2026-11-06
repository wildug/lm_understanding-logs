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
    r=int((s>0.05*s[0]).sum()); outs.append(u[:,:r])
O=np.linalg.svd(np.hstack(outs),full_matrices=False)[0]
Qc=np.eye(384)-O@O.T
u,s,vt=np.linalg.svd(Wfc@Qc)
K=26; F=vt[:K].T; C=Wfc@F
ica=FastICA(n_components=K, random_state=0, max_iter=3000, whiten='unit-variance')
Z=ica.fit_transform(C); A=ica.mixing_
sk=skew(Z,axis=0); sgn=np.sign(sk)
G=np.linalg.inv(A).T*sgn; E=F@G; E=E/np.linalg.norm(E,axis=0)
q3,k3,v3,o3=H(0,3); OV3=o3@v3
cur=Wfc@E; prv=Wfc@(OV3@E)
cur=(cur-cur.mean(1,keepdims=True)); prv=(prv-prv.mean(1,keepdims=True))   # relative to average token (LN-like centering)
cz=cur/cur.std(0); pz=prv/prv.std(0)
# neurons strongly selective: cur z > 3 for token b, and prv z > 3 for token a
M=np.zeros((K,K))
for n in range(Wfc.shape[0]):
    a=np.where(pz[n]>2.5)[0]; b=np.where(cz[n]>2.5)[0]
    for i in a:
        for j in b: M[i,j]+=1
print("rows: prev token, cols: current token; count of neurons selective for both")
print(M.astype(int))
print("diag:", np.diag(M).astype(int))
print("neurons selective per current token:", (cz>2.5).sum(0))
print("neurons selective per prev token:", (pz>2.5).sum(0))
```
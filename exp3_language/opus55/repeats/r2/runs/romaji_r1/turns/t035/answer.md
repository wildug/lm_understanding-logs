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
res={}
for seed in [0,1]:
    ica=FastICA(n_components=K, random_state=seed, max_iter=5000, whiten='unit-variance')
    Z=ica.fit_transform(C); A=ica.mixing_
    sk=skew(Z,axis=0); sgn=np.sign(sk)
    G=np.linalg.inv(A).T*sgn; E=F@G; E=E/np.linalg.norm(E,axis=0)
    res[seed]=E
# consistency of ICA solutions between seeds
M=np.abs(res[0].T@res[1]); print("ICA seed match (max cos per comp):", M.max(1).round(2))
E=res[0]
q3,k3,v3,o3=H(0,3); OV3=o3@v3
PEo=(np.eye(384)-F@F.T)@(OV3@E)     # prev-token features orthogonal to current-token space
print("fraction of OV3 E outside F:", (np.linalg.norm(PEo,axis=0)/np.linalg.norm(OV3@E,axis=0)).round(2))
cur=Wfc@E; prv=Wfc@PEo
cur=cur-cur.mean(1,keepdims=True); prv=prv-prv.mean(1,keepdims=True)
cz=cur/cur.std(0); pz=prv/prv.std(0)
Mx=np.zeros((K,K))
for n in range(Wfc.shape[0]):
    a=np.where(pz[n]>2.5)[0]; b=np.where(cz[n]>2.5)[0]
    for i in a:
        for j in b: Mx[i,j]+=1
print(Mx.astype(int))
d=np.diag(Mx); rs=Mx.sum(1); cs=Mx.sum(0)
print("diag", d.astype(int)); print("row sums", rs.astype(int)); print("col sums", cs.astype(int))
print("diag / expected(rs*cs/total):", (d/(rs*cs/Mx.sum()+1e-9)).round(1))
```
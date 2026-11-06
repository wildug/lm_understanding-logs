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
rows={}
b0=W['ln1_b.0']
for j in range(6):
    s_=slice(j*hd,(j+1)*hd); q,k,v,o=H(0,j)
    r=k.T@(W['W_q.0'][s_]@b0); rows[f"L0H{j} r"]=r@E
    uu,ss,vv=np.linalg.svd(q.T@k); rows[f"L0H{j} kdir"]=ss[0]*(vv[0]@E); rows[f"L0H{j} qdir"]=ss[0]*(uu[:,0]@E)
for l in range(1,4):
    b=W[f'ln1_b.{l}']
    for j in range(6):
        s_=slice(j*hd,(j+1)*hd); q,k,v,o=H(l,j)
        rows[f"L{l}H{j} r"]=(k.T@(W[f'W_q.{l}'][s_]@b))@E
print("token idx:    ", np.arange(26))
for n,vv in rows.items():
    z=(vv-vv.mean())/vv.std()
    print(f"{n:12s}", z.round(1))
```
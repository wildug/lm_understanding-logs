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
Ec=E-E.mean(1,keepdims=True)
print("token idx ", np.arange(K))
for l in range(4):
    for j in range(6):
        q,k,v,o=H(l,j); QK=q.T@k
        S=E.T@QK@E           # query token a (rows), key token b (cols)
        Sc=S-S.mean(0,keepdims=True)   # remove key-only effect? keep relative to other queries
        dg=np.diag(S)-(S.sum(1)-np.diag(S))/(K-1)   # same-token score relative to other keys for that query
        z=(dg-dg.mean())/dg.std()
        print(f"L{l}H{j} same-vs-other mean {dg.mean():+.2f} sd {dg.std():.2f}; z:", z.round(1))
```
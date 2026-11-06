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
print("idx      ", np.arange(K))
for (l,j) in [(0,0),(0,3),(0,5),(1,0),(1,1),(2,0),(3,3),(3,4)]:
    q,k,v,o=H(l,j)
    print(f"L{l}H{j} |OV E| ", np.linalg.norm(o@v@E,axis=0).round(2))
q,k,v,o=H(3,3); q3,k3,v3,o3=H(0,3)
Mi=q.T@k@o3@v3
print("L3H3 induction diag E^T Mi E:", np.diag(E.T@Mi@E).round(2))
for l in range(1,4):
    Wf=W[f'W_fc.{l}']*W[f'ln2_w.{l}']
    print(f"MLP{l} read", np.linalg.norm(Wf@E,axis=0).round(1))
print("W_proj.0 write onto E (how much MLP0 writes along token dirs)", np.linalg.norm(E.T@W['W_proj.0'],axis=1).round(1))
```
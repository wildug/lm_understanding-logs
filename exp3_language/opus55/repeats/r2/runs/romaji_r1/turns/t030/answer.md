```python
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
from sklearn.decomposition import FastICA
from scipy.stats import kurtosis, skew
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
K=26
F=vt[:K].T; C=Wfc@F
ica=FastICA(n_components=K, random_state=0, max_iter=3000, whiten='unit-variance')
Z=ica.fit_transform(C); A=ica.mixing_
sk=skew(Z,axis=0); sgn=np.sign(sk)
G=np.linalg.inv(A).T*sgn      # columns: token coords in F space
E=F@G                          # residual directions of tokens (unnormalized)
E=E/np.linalg.norm(E,axis=0)
# check: neuron responses to each token
cur=Wfc@E    # 1536 x K
order=np.argsort(-np.abs(sk))
print("skew", sk[order].round(1))
q3,k3,v3,o3=H(0,3); OV3=o3@v3
PE=OV3@E   # prev-token representation of each token
prv=Wfc@PE
# selectivity: for each neuron, top current token and its margin
def topk(M):
    srt=np.sort(M,axis=1); return M.argmax(1), srt[:,-1]-srt[:,-2]
ct,cm=topk(cur); pt,pm=topk(prv)
print("neurons per top current token:", np.bincount(ct,minlength=K))
print("cur response scale per token (mean of max-abs):", np.abs(cur).max(0).round(1))
print("prev response scale per token:", np.abs(prv).max(0).round(1))
np.save('/tmp/E.npy',E)
```
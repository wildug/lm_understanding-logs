```python
import numpy as np
from sklearn.cluster import KMeans
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j,gain=True):
    g=W[f'ln1_w.{l}'] if gain else 1.0; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
def proj_out(M,Bs):
    B=np.linalg.qr(np.hstack(Bs))[0]; return M-(M@B)@B.T
H=[head(0,j) for j in range(6)]
Fc=W['W_fc.0']*W['ln2_w.0']
P=rowsp(np.vstack([H[3][0],H[3][1],H[0][0],H[0][1]]),24)
O=colsp(np.hstack([H[j][3]@H[j][2] for j in range(6)]),40)
Fr=proj_out(Fc,[P,O])
U,S,Vt=np.linalg.svd(Fr,full_matrices=False)
Tm=Vt[:26].T
w=Fc@Tm   # neuron weights in token space (26-d), from full Fc
nrm=np.linalg.norm(w,axis=1)
print("norm quantiles",np.quantile(nrm,[0.1,0.5,0.9,0.99]))
# whiten token space by singular values? Use raw
wn=w/nrm[:,None]
sel=nrm>np.quantile(nrm,0.3)
X=wn[sel]
C=X@X.T; np.fill_diagonal(C,-1)
print("median max-cos to another neuron:",np.median(C.max(1)))
# random baseline for 26-d
R=np.random.default_rng(0).normal(size=X.shape); R/=np.linalg.norm(R,axis=1,keepdims=True)
CR=R@R.T; np.fill_diagonal(CR,-1); print("random median max-cos:",np.median(CR.max(1)))
for k in [16,20,22,24,26,28,30,34]:
    km=KMeans(n_clusters=k,n_init=5,random_state=0).fit(X)
    print(k, round(km.inertia_,1))
```
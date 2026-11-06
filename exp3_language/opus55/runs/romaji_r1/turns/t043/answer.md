```python
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
np.set_printoptions(precision=3, suppress=True, linewidth=220)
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
fn=np.linalg.norm(Fc,axis=1); big=fn>1.2
P=rowsp(np.vstack([H[3][0],H[3][1],H[0][0],H[0][1]]),24)
O=colsp(np.hstack([H[j][3]@H[j][2] for j in range(6)]),40)
Fr=proj_out(Fc,[P,O]); Tm=np.linalg.svd(Fr[big],full_matrices=False)[2][:26].T
w=Fc[big]@Tm
nr=np.linalg.norm(w,axis=1)
X=w/nr[:,None]
print("n",len(X))
for k in [12,16,20,22,24,26,28,30,32,36,40]:
    km=KMeans(n_clusters=k,n_init=10,random_state=0).fit(X)
    sil=silhouette_score(X,km.labels_,metric='cosine')
    sizes=np.sort(np.bincount(km.labels_))[::-1]
    print(k, "inertia %.1f sil %.3f"%(km.inertia_,sil), "sizes",sizes)
```
```python
import numpy as np
from sklearn.cluster import KMeans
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
print("big neurons",big.sum())
# use the big neurons' full rows: SVD to find their input space
Fb=Fc[big]
s=np.linalg.svd(Fb,compute_uv=False); print("big-neuron full input sv:",s[:60])
s2=np.linalg.svd(Fc[~big],compute_uv=False); print("small-neuron input sv:",s2[:20])
```
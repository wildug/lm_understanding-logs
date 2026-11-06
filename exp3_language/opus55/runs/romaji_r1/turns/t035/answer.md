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
Tm=Vt[:30].T
w=Fc@Tm
nrm=np.linalg.norm(w,axis=1)
print("hist of norms:",np.histogram(nrm,bins=20)[0], np.histogram(nrm,bins=20)[1].round(2))
big=nrm>1.0
print("num big",big.sum())
# full-row norms for comparison
fn=np.linalg.norm(Fc,axis=1); print("full row norm big vs small:",fn[big].mean(),fn[~big].mean())
# How much of big neurons' row energy is in token space?
print("frac token-space energy big:", (nrm[big]**2/fn[big]**2).mean(), " small:", (nrm[~big]**2/fn[~big]**2).mean())
X=w[big]/nrm[big,None]
C=X@X.T; np.fill_diagonal(C,-1)
print("big: median max-cos",np.median(C.max(1)))
# per-dimension: singular values of big neurons' token weights
print("sv of big-neuron token weights:",np.linalg.svd(w[big],compute_uv=False)[:32])
print("sv of small-neuron token weights:",np.linalg.svd(w[~big],compute_uv=False)[:32])
```
```python
import numpy as np
import scipy.cluster.hierarchy as sch
hd=64
w0=W['ln1_w.0']
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def sub(M,k):
    U,S,Vt=np.linalg.svd(M); return Vt[:k].T
O2=OV(0,2)
F=W['W_fc.0']*W['ln2_w.0']
nf=np.linalg.norm(F,axis=1); act=np.where(nf>1.5)[0]
Fa=F[act]
# input subspace of active neurons: top 40
U,S,Vt=np.linalg.svd(Fa); print('active sv',np.round(S[:45],2))
Rin=Vt[:40].T
# decompose input subspace: part reachable via O2 output (prev token) vs rest
O2out=np.linalg.svd(O2)[0][:,:24]
print('active-in top40 vs O2out',np.round(np.linalg.svd(Rin.T@O2out,compute_uv=False),2))
```
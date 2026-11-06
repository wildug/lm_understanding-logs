<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64; d=384
def hm(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*g1[None,:], W[f'W_k.{l}'][s]*g1[None,:], W[f'W_v.{l}'][s]*g1[None,:], W[f'W_o.{l}'][:,s])
for l in range(4):
    Ms=[];OVs=[]
    for j in range(H):
        q,k,v,o=hm(l,j)
        Ms.append((q.T@k/8).flatten()); OVs.append((o@v).flatten())
    Ms=np.array(Ms); OVs=np.array(OVs)
    def cosm(A):
        n=np.linalg.norm(A,axis=1); return (A@A.T)/np.outer(n,n)
    print("layer",l,"QK cos\n",cosm(Ms)); print("OV cos\n",cosm(OVs))
# L1: remove shared rank-1 and see residual structure
l=1
Ms=[]
for j in range(H):
    q,k,v,o=hm(l,j); Ms.append(q.T@k/8)
Mm=np.mean(Ms,0)
u,s,vt=np.linalg.svd(Mm); print("mean-QK-L1 sv",s[:25])
for j in range(H):
    R=Ms[j]-Mm
    sv=np.linalg.svd(R,compute_uv=False); print(j,"resid sv",sv[:6], "norm resid/ total",np.linalg.norm(R)/np.linalg.norm(Ms[j]))
```
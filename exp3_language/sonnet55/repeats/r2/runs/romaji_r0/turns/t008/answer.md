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
Wq,Wk,Wv,Wo=hm(0,3)
M3=Wq.T@Wk/8
u,s,vt=np.linalg.svd(M3)
print(s[:40])
for k in [10,20,28,32]:
    Uk=u[:,:k]; Vk=vt[:k].T
    cosang=np.linalg.svd(Uk.T@Vk,compute_uv=False)
    print(k,"principal cos between q-side and k-side subspaces:",cosang[:5],cosang[-5:], "mean",cosang.mean())
# T from union
k=28
Uk=u[:,:k]; Vk=vt[:k].T
# check heads' in-dirs energy in q-side subspace of H3 and k-side subspace
def energy(vec,B):
    return float(np.linalg.norm(B.T@vec)**2/np.linalg.norm(vec)**2)
for j in range(H):
    Wq_,Wk_,Wv_,Wo_=hm(0,j)
    M=Wq_.T@Wk_/8
    uu,ss,vv=np.linalg.svd(M)
    OV=Wo_@Wv_
    a,b,c=np.linalg.svd(OV)
    print(f"H{j}: qdir E in H3-q-sub {energy(uu[:,0],Uk):.2f}, in H3-k-sub {energy(uu[:,0],Vk):.2f}; kdir E {energy(vv[0],Uk):.2f},{energy(vv[0],Vk):.2f}; OVin1 {energy(c[0],Uk):.2f},{energy(c[0],Vk):.2f} OVin2 {energy(c[1],Uk):.2f},{energy(c[1],Vk):.2f}")
# top-10 dims
print("random baseline", 28/384)
```
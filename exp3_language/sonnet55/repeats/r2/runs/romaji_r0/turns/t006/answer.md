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
# L0 head OV top output dirs & input dirs
OVd={}
for j in range(H):
    Wq,Wk,Wv,Wo=hm(0,j)
    OV=Wo@Wv
    u,s,vt=np.linalg.svd(OV)
    OVd[j]=(u[:,:3],s[:3],vt[:3])
    # QK top dirs
    M=Wq.T@Wk/8
    uq,sq,vq=np.linalg.svd(M)
    print(f"L0H{j} QK top query-in dir vs OV input dirs cos:", np.abs(vt[:3]@uq[:,0]), " key-in dir vs OV in:", np.abs(vt[:3]@vq[0]))
# output dirs of rank-2 heads: overlap
allo=np.array([OVd[j][0][:,0] for j in range(H)]); print("top output dirs cos\n",np.abs(allo@allo.T))
allo2=np.array([OVd[j][0][:,1] for j in range(H)]); print("2nd output dirs cos vs top\n",np.abs(allo2@allo.T))
allin=np.array([OVd[j][2][0] for j in range(H)]); print("top OV input dirs cos\n",np.abs(allin@allin.T))
# L1 shared key top dir and its alignment with L0 head outputs
for l in [1,2,3]:
    V=[];Uq=[]
    for j in range(H):
        Wq,Wk,Wv,Wo=hm(l,j); M=Wq.T@Wk/8
        u,s,vt=np.linalg.svd(M); V.append(vt[0]); Uq.append(u[:,0])
    # align signs to first
    V=np.array(V); Uq=np.array(Uq)
    for arr,nm in [(V,'key'),(Uq,'query')]:
        v=arr.copy()
        for i in range(H):
            if v[i]@v[0]<0: v[i]*=-1
        m=v.mean(0); m/=np.linalg.norm(m)
        print(f"L{l} mean {nm} dir; cos with L0 heads' top out dir:", np.abs(allo@m), "2nd:",np.abs(allo2@m))
```
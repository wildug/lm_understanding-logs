```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
_,s3,vt3=np.linalg.svd(hp(0,3)[2])
_,s0,vt0=np.linalg.svd(hp(0,0)[2])
_,sp,vtp=np.linalg.svd(np.vstack([hp(0,3)[0],hp(0,3)[1]]))
# combined L0 input space from all heads' q,k,v and fc
allL0=np.vstack([np.vstack(hp(0,j)[:3]) for j in range(6)])
_,sa,vta=np.linalg.svd(allL0)
for j in [1,2,4,5,0]:
    Wq,Wk,Wv,Wo=hp(0,j)
    U,S,Vt=np.linalg.svd(Wq.T@Wk)
    for nm,v in [('q0',U[:,0]),('k0',Vt[0]),('q1',U[:,1]),('k1',Vt[1])]:
        fr=lambda B,k: np.linalg.norm(B[:k]@v)**2
        print(f'L0H{j} {nm}: in L0H3-V top20 {fr(vt3,20):.2f} top40 {fr(vt3,40):.2f} top64 {fr(vt3,64):.2f} | L0H0-V top20 {fr(vt0,20):.2f} | L0H3-QK top20 {fr(vtp,20):.2f} top40 {fr(vtp,40):.2f} | allL0 top40 {fr(vta,40):.2f} top80 {fr(vta,80):.2f}')
```
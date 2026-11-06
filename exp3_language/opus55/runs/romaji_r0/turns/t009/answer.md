```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
# input plane f: union of top-2 right sing vecs of OV of L0H1,2,4,5
Fin=np.hstack([np.linalg.svd(OVl(0,j))[2][:2].T for j in [1,2,4,5]])
u,s,_=np.linalg.svd(Fin); print('Fin sv',s); f=u[:,:2]
# also q,k dirs
for j in [1,2,4,5]:
    uq,sq,vk=np.linalg.svd(QKl(0,j))
    print(j,'q in f %.2f'%np.linalg.norm(f.T@uq[:,0]),' k in f %.2f'%np.linalg.norm(f.T@vk[0]))
# L0H3 query-side and key-side subspaces
uq,sq,vk=np.linalg.svd(QKl(0,3))
Q3=uq[:,:20]; K3=vk[:20].T
print('f in Q3 %.2f, in K3 %.2f'%(np.linalg.norm(Q3.T@f)**2/2, np.linalg.norm(K3.T@f)**2/2))
# L0H3 value input subspace
_,_,v3=np.linalg.svd(OVl(0,3)); V3=v3[:28].T
print('f in V3 %.2f'%(np.linalg.norm(V3.T@f)**2/2))
print('Q3 vs V3 overlap (avg sq cos) %.2f'%(np.linalg.norm(Q3.T@V3)**2/20), ' K3 vs V3 %.2f'%(np.linalg.norm(K3.T@V3)**2/20), ' Q3 vs K3 %.2f'%(np.linalg.norm(Q3.T@K3)**2/20))
# L0H0
uq0,sq0,vk0=np.linalg.svd(QKl(0,0)); _,so0,v0=np.linalg.svd(OVl(0,0))
print('L0H0 qk sv',sq0[:6],' f in Q0 %.2f K0 %.2f'%(np.linalg.norm(uq0[:,:5].T@f)**2/2,np.linalg.norm(vk0[:5].T@f)**2/2))
# random baseline for 20-dim subspace capture of 2-dim plane: 20/384
print('baseline 20/384=%.3f'%(20/384))
```
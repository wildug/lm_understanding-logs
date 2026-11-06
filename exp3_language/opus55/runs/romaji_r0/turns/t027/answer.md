```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
def orth(M,k):
    u,s,_=np.linalg.svd(M,full_matrices=False); return u[:,:k]
uq3,_,vk3=np.linalg.svd(QKl(0,3)); uq0,_,vk0=np.linalg.svd(QKl(0,0))
Pos=orth(np.hstack([uq3[:,:30],vk3[:30].T,uq0[:,:10],vk0[:10].T]),40)
_,_,v3=np.linalg.svd(OVl(0,3)); _,_,v0=np.linalg.svd(OVl(0,0))
Tok=orth(np.hstack([v3[:28].T,v0[:16].T]),32)
print('Pos-Tok overlap (sum sq cos / 32): %.2f'%(np.linalg.norm(Pos.T@Tok)**2/32))
for j in [1,2,4,5,0,3]:
    u,s,vt=np.linalg.svd(QKl(0,j)); _,so,vo=np.linalg.svd(OVl(0,j))
    for nm,v in [('q',u[:,0]),('k',vt[0]),('v1',vo[0]),('v2',vo[1])]:
        print(f'L0H{j} {nm}: Pos {np.linalg.norm(Pos.T@v)**2:.2f} Tok {np.linalg.norm(Tok.T@v)**2:.2f} both {np.linalg.norm(orth(np.hstack([Pos,Tok]),72).T@v)**2:.2f}', end=' | ')
    print()
print('baseline Pos 40/384=%.2f Tok 32/384=%.2f'%(40/384,32/384))
```
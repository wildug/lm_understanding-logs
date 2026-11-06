```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def top(v,k=8): 
    idx=np.argsort(-np.abs(v))[:k]; return [(int(i),round(float(v[i]),2)) for i in idx]
rn=np.linalg.norm(W['W_proj.3'],axis=1); order=np.argsort(-rn); rem=order[:40]
A=W['W_proj.3'].copy(); A[rem]=0
Ua,Sa,_=np.linalg.svd(A,full_matrices=False)
Wq,Wk,Wv,Wo=hp(3,3); B=Wo@Wv; B[rem]=0
Uc,Sc,_=np.linalg.svd(Ua[:,:40].T@B,full_matrices=False)
Cdir=Ua[:,:40]@Uc[:,:23]
print('frac of each proj3 dir (after removal) inside 23-dim copy space:')
print(np.array([np.linalg.norm(Cdir.T@Ua[:,i])**2 for i in range(32)]).round(2))
print(Sa[:32].round(1))
# Which L3 heads write the weak dirs 23..26
for i in range(20,28):
    u=Ua[:,i]
    w=[np.linalg.norm(u@(hp(3,j)[3]@hp(3,j)[2])) for j in range(6)]
    w2=[np.linalg.norm(u@(hp(2,j)[3]@hp(2,j)[2])) for j in range(6)]
    print(i,Sa[i].round(1),'L3 heads write',np.round(w,2),' L2 heads',np.round(w2,2),'MLP2 %.1f'%np.linalg.norm(u@W['W_proj.2']), top(u,6))
```
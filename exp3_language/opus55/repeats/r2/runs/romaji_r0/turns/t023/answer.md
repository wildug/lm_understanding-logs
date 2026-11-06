```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
mass=[21,99,58,39,184,383,5,219]
A=W['W_proj.3'].copy(); A[mass]=0
Ur,Sr,_=np.linalg.svd(A,full_matrices=False); R=Ur[:,:27]
def top(v,k=6): 
    idx=np.argsort(-np.abs(v))[:k]; return [(int(i),round(float(v[i]),2)) for i in idx]
for j in [4,3,1]:
    Wq,Wk,Wv,Wo=hp(3,j); OV=Wo@Wv
    U,S,Vt=np.linalg.svd(OV)
    print(f'L3H{j} OV sv', S[:8].round(1))
    for i in range(5):
        print('  ',i, 'out', top(U[:,i]), 'frac in R27 %.2f'%np.linalg.norm(R.T@U[:,i])**2, '| in', top(Vt[i]))
# what fraction of original proj3 weak dims are massive
Uo,So,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
for i in range(20,30): print(i, So[i].round(1), top(Uo[:,i],6))
```
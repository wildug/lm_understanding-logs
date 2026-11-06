```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def top(v,k=8): 
    idx=np.argsort(-np.abs(v))[:k]; return [(int(i),round(float(v[i]),2)) for i in idx]
Uo,So,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
OV3=hp(3,3)[3]@hp(3,3)[2]
_,_,Vt=np.linalg.svd(Uo[:,:28].T@OV3); Vin=Vt[:23].T
Uc,_,_=np.linalg.svd(Uo[:,:28].T@OV3); Cout=Uo[:,:28]@Uc[:,:23]
# extra output dirs = top-28 proj3 minus copy space
E=Uo[:,:28]-Cout@(Cout.T@Uo[:,:28]); Ue,Se,_=np.linalg.svd(E,full_matrices=False); E=Ue[:,:5]
print('extra dims strength', Se[:7].round(2))
for i in range(5): print(' extra',i,top(E[:,i]))
OV4=hp(3,4)[3]@hp(3,4)[2]
M=E.T@OV4
u,s,vt=np.linalg.svd(M)
print('L3H4 -> extra sv', s.round(2), '; L3H4 -> copy-space sv', np.linalg.svd(Cout.T@OV4,compute_uv=False)[:6].round(2))
for i in range(4):
    v=vt[i]; print('  input dir',i,'overlap with copy Vin %.2f'%np.linalg.norm(Vin.T@v)**2, top(v,8))
# Also MLP3: which inputs drive extra dims?  Look at neurons writing extra dims strongly
c=E.T@W['W_proj.3']
nn=np.linalg.norm(c,axis=0); idx=np.argsort(-nn)[:10]
print('top MLP3 neurons writing extra dims', idx, nn[idx].round(2), 'median', np.median(nn).round(2))
```
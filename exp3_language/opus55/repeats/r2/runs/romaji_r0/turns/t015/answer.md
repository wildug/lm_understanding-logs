```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
Up,Sp,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
H=6;hd=64
s=slice(3*hd,4*hd); Wo33=W['W_o.3'][:,s]
U3,S3,_=np.linalg.svd(Wo33,full_matrices=False)
# L3H3 top 25 output dirs after projecting into proj3 top-40
Uq,Sq,_=np.linalg.svd(Up[:,:40].T@Wo33,full_matrices=False)
R=Up[:,:40]@Uq[:,:25]   # 25-dim readout guess
print('W_proj3 sv idx: energy fraction of each top-40 proj3 singular vector inside R25:')
print(np.array([np.linalg.norm(R.T@Up[:,i])**2 for i in range(40)]).round(2))
print(Sp[:40].round(1))
# Each L3 head / W_o.3 and W_proj.2 / W_o.2 energy in R25 vs random
for nm in ['W_o.3','W_proj.3','W_o.2','W_proj.2','W_o.1','W_proj.1','W_o.0','W_proj.0']:
    A=W[nm]; print(nm,'frac energy in R25 %.3f (random %.3f)'%(np.linalg.norm(R.T@A)**2/np.linalg.norm(A)**2, 25/384))
for j in range(H):
    sl=slice(j*hd,(j+1)*hd); A=W['W_o.3'][:,sl]
    print(f'L3H{j} Wo frac in R25 %.3f'%(np.linalg.norm(R.T@A)**2/np.linalg.norm(A)**2), 'sv in R25', np.linalg.svd(R.T@A,compute_uv=False)[:26].round(2))
```
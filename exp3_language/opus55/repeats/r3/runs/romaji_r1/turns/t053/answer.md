```python
import numpy as np
Up,sp,_=np.linalg.svd(W['W_proj.3'])
for h in range(6):
    s=slice(64*h,64*h+64)
    w=W['ln1_w.3']
    OV=W['W_o.3'][:,s]@(W['W_v.3'][s]*w)
    uo,so,_=np.linalg.svd(OV)
    # fraction of OV output energy in the top-k W_proj.3 column space, per k
    fr=[np.linalg.norm(Up[:,:k].T@OV)**2/np.linalg.norm(OV)**2 for k in [20,24,26,28,30,35,40]]
    print('L3H%d'%h, 'OV energy in projtop-k (k=20,24,26,28,30,35,40):', np.round(fr,3), ' rand k/384 for 28:', round(28/384,3))
# per-direction: how much each W_proj.3 singular dir is written by L3 heads OV (summed)
OVall=np.hstack([W['W_o.3'][:,64*h:64*h+64]@(W['W_v.3'][64*h:64*h+64]*W['ln1_w.3']) for h in range(6)])
contrib=[np.linalg.norm(Up[:,i]@OVall)/np.linalg.norm(OVall)*np.sqrt(384) for i in range(40)]
print('per proj3 dir, L3 OV write ratio vs random:', np.round(contrib,2))
```
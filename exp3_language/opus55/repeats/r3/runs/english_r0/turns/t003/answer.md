```python
import numpy as np
hs=lambda j: slice(64*j,64*j+64)
lw=W['ln1_w.0']
print('ln1_w.0 sorted desc first 60:',np.round(np.sort(lw)[::-1][:60],2))
print('counts >0.5,>0.3,>0.2,>0.1:',[(t,int((lw>t).sum())) for t in [0.5,0.3,0.2,0.1,0.05]])
for j in range(6):
    s=hs(j)
    OV=W['W_o.0'][:,s]@(W['W_v.0'][s]*lw)
    sv=np.linalg.svd(OV,compute_uv=False)
    svv=np.linalg.svd(W['W_v.0'][s]*lw,compute_uv=False)
    print('L0H',j,'OV sv',np.round(sv[:40],2))
    print('      Vd sv',np.round(svv[:40],2))
St=np.vstack([W['W_q.0']*lw,W['W_k.0']*lw,W['W_v.0']*lw])
sv=np.linalg.svd(St,compute_uv=False); print('stack qkv sv',np.round(sv[:200],2))
Sv=np.linalg.svd(W['W_v.0']*lw,compute_uv=False); print('W_v.0*lw sv',np.round(Sv[:80],2))
Sraw=np.linalg.svd(W['W_v.0'],compute_uv=False); print('W_v.0 raw sv',np.round(Sraw[:80],2))
```
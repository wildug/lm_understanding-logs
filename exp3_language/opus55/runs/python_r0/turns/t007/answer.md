```python
import numpy as np
lw=W['ln1_w.0']
A=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])
s_raw=np.linalg.svd(A,compute_uv=False)
s_eff=np.linalg.svd(A*lw,compute_uv=False)
print('raw stacked qkv.0 sv:',np.round(s_raw[:80],2))
print('raw tail',np.round(s_raw[[100,150,200,250,300,383]],2))
print('eff (x lw) sv:',np.round(s_eff[:80],2))
print('eff tail',np.round(s_eff[[100,150,200,250,300,383]],2))
for nm in ['W_q.0','W_k.0','W_v.0','W_fc.0']:
    s=np.linalg.svd(W[nm],compute_uv=False); print(nm,np.round(s[:40],2),'...',np.round(s[[60,100,150,200,300,383]],2))
print('sorted ln1_w.0',np.round(np.sort(lw)[::-1][:60],2))
print('hist ln1_w.0',np.histogram(lw,bins=20))
```
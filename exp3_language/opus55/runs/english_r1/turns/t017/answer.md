```python
import numpy as np
lw0=W['ln1_w.0']
B=np.where(lw0<0.3)[0]; A=np.where(lw0>=0.3)[0]
for nm,M in [('V2 raw',W['W_v.0'][128:192]),('V2 folded',W['W_v.0'][128:192]*lw0),('fc0 folded ln2',W['W_fc.0']*W['ln2_w.0'])]:
    for gname,g in [('B',B),('A',A)]:
        s=np.linalg.svd(M[:,g],compute_uv=False)
        print(nm,gname,np.round(s[:40],2))
# random baseline for 64 x 283 with std 0.02
s=np.linalg.svd(np.random.randn(64,len(B))*0.02,compute_uv=False); print('rand',np.round(s[:5],2))
print('ln1_w.0 group B values percentile',np.round(np.percentile(lw0[B],[0,10,25,50,75,90,100]),3))
```
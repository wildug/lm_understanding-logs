```python
import numpy as np
hd=64
w0=W['ln1_w.0']
s2=slice(128,192)
A=(W['W_q.0'][s2]*w0).T@(W['W_k.0'][s2]*w0)
print('A02 sv',np.round(np.linalg.svd(A,compute_uv=False)[:30],2))
M=W['W_fc.0']*W['ln2_w.0']
sv=np.linalg.svd(M,compute_uv=False)
print('fc0 sv 30-120',np.round(sv[30:120:3],2))
print('count fc0 sv>1.5',(sv>1.5).sum(),'>2',(sv>2).sum(),'>1.2',(sv>1.2).sum())
M=W['W_fc.0']
sv=np.linalg.svd(M,compute_uv=False); print('raw fc0', (sv>1.5).sum(),(sv>2).sum(),np.round(sv[[0,10,20,30,40,50,60,80,100,150,200,300,383]],2))
for nm in ['W_q.0','W_k.0','W_v.0','W_o.0','W_proj.0']:
    sv=np.linalg.svd(W[nm],compute_uv=False); print(nm,(sv>1.0).sum(),(sv>1.5).sum(),np.round(sv[[0,10,20,30,40,50,60,80,100,150,200,300,383]],2))
```
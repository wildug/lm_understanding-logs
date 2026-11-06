```python
import numpy as np
np.set_printoptions(linewidth=200)
hs=lambda j: slice(64*j,64*j+64)
for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
    for l in range(4):
        a=W[f'{nm}.{l}']; o=np.argsort(-np.abs(a-np.median(a)))[:6]
        print(nm,l,'extreme dims',list(o),np.round(a[o],2))
# coordinate concentration of top singular vectors of QK and OV-read of layer0 heads
for j in range(6):
    s=hs(j); d=W['ln1_w.0']
    Q=W['W_q.0'][s]*d; K=W['W_k.0'][s]*d; V=W['W_v.0'][s]*d
    A=Q.T@K
    u,sv,vt=np.linalg.svd(A)
    for name,vec in [('qdir',u[:,0]),('kdir',vt[0]),('vdir',np.linalg.svd(V)[2][0])]:
        o=np.argsort(-np.abs(vec))[:5]
        print(f'L0H{j} {name} top coords',list(o),np.round(vec[o],2),'participation',round(float(1/np.sum(vec**4)),1))
```
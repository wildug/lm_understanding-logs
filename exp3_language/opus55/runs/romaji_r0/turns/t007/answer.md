```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
w=W['ln1_w.0']; b=W['ln1_b.0']
dirs={}
for j in range(6):
    s=slice(64*j,64*j+64)
    Q=W['W_q.0'][s]*w; K=W['W_k.0'][s]*w; V=W['W_v.0'][s]*w
    QK=Q.T@K
    u,sv,vt=np.linalg.svd(QK)
    OV=W['W_o.0'][:,s]@V
    uo,so,vo=np.linalg.svd(OV)
    dirs[j]=dict(q=u[:,0],k=vt[0],v1=vo[0],v2=vo[1],o1=uo[:,0],o2=uo[:,1],sv=sv[0])
    # bias terms
    qb=W['W_q.0'][s]@b; kb=W['W_k.0'][s]@b
    print(j,'|qb|=%.3f |kb|=%.3f'%(np.linalg.norm(qb),np.linalg.norm(kb)), ' key-pref from qbias norm %.3f'%np.linalg.norm(qb@K))
names=['q','k','v1','v2']
for a in [1,2,4,5]:
    for b2 in [1,2,4,5]:
        M=np.array([[abs(dirs[a][x]@dirs[b2][y]) for y in names] for x in names])
        print(a,b2); print(M)
```
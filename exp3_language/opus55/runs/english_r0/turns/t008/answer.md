```python
import numpy as np
hd=64
w=W['ln1_w.0']
s=slice(2*hd,3*hd)
Q=W['W_q.0'][s]*w; K=W['W_k.0'][s]*w
Uq,Sq,Vq=np.linalg.svd(Q); Uk,Sk,Vk=np.linalg.svd(K)
print('Sq',np.round(Sq[:30],2)); print('Sk',np.round(Sk[:30],2))
for k in [4,8,12,16,24]:
    c=np.linalg.svd(Vq[:k]@Vk[:k].T,compute_uv=False)
    print(k,'principal cos q-in vs k-in',np.round(c,2))
A=Q.T@K
# normality on support
print('normality', np.linalg.norm(A@A.T-A.T@A)/np.linalg.norm(A)**2)
ev,evec=np.linalg.eig(A)
o=np.argsort(-np.abs(ev))[:24]
print(np.round(ev[o],2)); print('abs',np.round(np.abs(ev[o]),2)); print('angle deg',np.round(np.degrees(np.angle(ev[o])),0))
```
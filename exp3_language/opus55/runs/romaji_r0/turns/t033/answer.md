```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
P=W['W_proj.3']; O=W['W_o.3']
rn=np.linalg.norm(P,axis=1); ro=np.linalg.norm(O,axis=1)
bad=set(np.argsort(-rn)[:6])|set(np.argsort(-ro)[:6])
keep=np.array([i for i in range(384) if i not in bad])
U,s,_=np.linalg.svd(P[keep])
for k in range(20,32):
    u=U[:,k]; o=np.argsort(-np.abs(u))
    print(k, f'{s[k]:.2f}', 'top coords', keep[o[:6]], 'energy top5 %.2f'%((u[o[:5]]**2).sum()))
# For comparison: top-5 energy of clean dirs
print('typical clean', [round(float((np.sort(U[:,k]**2)[::-1][:5]).sum()),2) for k in range(0,20)])
```
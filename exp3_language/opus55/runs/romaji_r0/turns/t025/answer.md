```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
P=W['W_proj.3']; O=W['W_o.3']
rn=np.linalg.norm(P,axis=1); ro=np.linalg.norm(O,axis=1)
print('W_proj.3 row norms top', np.argsort(-rn)[:12], np.sort(rn)[::-1][:12], ' median', np.median(rn))
print('W_o.3 row norms top', np.argsort(-ro)[:12], np.sort(ro)[::-1][:12], ' median', np.median(ro))
for nm in ['W_proj.0','W_proj.1','W_proj.2','W_o.0','W_o.1','W_o.2']:
    r=np.linalg.norm(W[nm],axis=1); print(nm, np.argsort(-r)[:8], np.sort(r)[::-1][:8].round(2), 'median %.2f'%np.median(r))
# remove outlier coords and recompute spectrum
bad=set(np.argsort(-rn)[:6])|set(np.argsort(-ro)[:6])
keep=np.array([i for i in range(384) if i not in bad])
print('removed',sorted(bad))
s=np.linalg.svd(P[keep],compute_uv=False); print('W_proj.3 w/o outliers sv', s[:40])
U,s2,_=np.linalg.svd(P[keep])
kur=[(U[:,k]**4).sum()*len(keep) for k in range(36)]
print('kurtosis', np.array(kur))
```
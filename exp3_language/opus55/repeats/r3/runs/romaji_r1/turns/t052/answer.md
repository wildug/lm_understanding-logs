```python
import numpy as np
for name in ['W_proj.3','W_o.3','W_proj.2','W_o.2']:
    s=np.linalg.svd(W[name],compute_uv=False)
    r=s[:-1]/s[1:]
    print(name, np.round(s[:40],2))
    print('   biggest gaps (index:ratio):', sorted([(i+1, round(float(r[i]),3)) for i in range(60)], key=lambda x:-x[1])[:5])
# combined final writers
U1=np.linalg.svd(W['W_proj.3'])[0]; 
Wst=np.hstack([W['W_proj.3']/np.linalg.norm(W['W_proj.3']), W['W_o.3']/np.linalg.norm(W['W_o.3'])])
s=np.linalg.svd(Wst,compute_uv=False); r=s[:-1]/s[1:]
print('stack', np.round(s[:40],3)); print(sorted([(i+1, round(float(r[i]),3)) for i in range(60)], key=lambda x:-x[1])[:5])
```
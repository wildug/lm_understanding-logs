```python
import numpy as np
lw0=W['ln1_w.0']
B=np.where(lw0<0.3)[0]; A=np.where(lw0>=0.3)[0]
init=0.02*np.sqrt(64*len(B))
for j in range(6):
    Vb=W['W_v.0'][64*j:64*j+64][:,B]; Va=W['W_v.0'][64*j:64*j+64][:,A]
    s=np.linalg.svd(Vb,compute_uv=False)
    print(j,'|V raw on B|',round(float(np.linalg.norm(Vb)),2),'init exp',round(init,2),'top sv B',np.round(s[:6],2),'| on A',round(float(np.linalg.norm(Va)),2),'init exp',round(0.02*np.sqrt(64*len(A)),2))
# Q,K raw on B for L0H2,H3
for j in [2,3]:
    for nm in ['W_q','W_k']:
        Mb=W[f'{nm}.0'][64*j:64*j+64][:,B]
        print(nm,j,'|raw on B|',round(float(np.linalg.norm(Mb)),2),'sv',np.round(np.linalg.svd(Mb,compute_uv=False)[:6],2))
```
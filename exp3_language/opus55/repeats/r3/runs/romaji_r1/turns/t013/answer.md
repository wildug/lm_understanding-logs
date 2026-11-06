```python
import numpy as np
w0=W['ln1_w.0']
for l in [1,2]:
    w=W[f'ln1_w.{l}']; b=W[f'ln1_b.{l}']
    for h in range(6):
        s=slice(64*h,64*h+64)
        Kr=W[f'W_k.{l}'][s]*w; qb=W[f'W_q.{l}'][s]@b
        kp=Kr.T@qb/8   # residual functional
        parts=[]
        for a in range(6):
            sa=slice(64*a,64*a+64)
            OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
            parts.append(np.linalg.norm(kp@OV))
        mlp=np.linalg.norm(kp@W['W_proj.0'])
        print(l,h,'|kp|=%.2f'%np.linalg.norm(kp),' via L0 heads:',np.round(parts,2),' via MLP0 proj: %.2f'%mlp, ' qb norm %.1f'%np.linalg.norm(qb))
```
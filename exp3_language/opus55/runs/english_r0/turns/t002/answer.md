```python
import numpy as np
w0=W['ln1_w.0']; print(np.round(np.sort(w0)[::12],3))
print('ln1_b.0 top',np.round(np.sort(np.abs(W['ln1_b.0']))[-10:],3))
d=384;hd=64
for l in range(4):
    w=W[f'ln1_w.{l}']
    for h in range(6):
        s=slice(h*hd,(h+1)*hd)
        Q=W[f'W_q.{l}'][s]*w; K=W[f'W_k.{l}'][s]*w
        A=Q.T@K
        S=(A+A.T)/2; Aa=(A-A.T)/2
        sv=np.linalg.svd(A,compute_uv=False)
        ev=np.linalg.eigvals(A)
        top=ev[np.argsort(-np.abs(ev))[:8]]
        print(l,h,'|A|',round(float(np.linalg.norm(A)),1),'sym/anti',round(float(np.linalg.norm(S)/np.linalg.norm(Aa)),2),'sv',np.round(sv[:6],1),'tr',round(float(np.trace(A)),1), 'ev',np.round(top,1))
```
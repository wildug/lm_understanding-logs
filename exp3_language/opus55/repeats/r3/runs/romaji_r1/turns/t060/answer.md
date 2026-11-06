```python
import numpy as np
w0=W['ln1_w.0']
QK3=np.vstack([W['W_q.0'][192:256]*w0,W['W_k.0'][192:256]*w0])
QK0=np.vstack([W['W_q.0'][0:64]*w0,W['W_k.0'][0:64]*w0])
Pos=np.linalg.svd(np.vstack([QK3,QK0]))[2][:24].T
# broad-head outputs (positional summaries)
Bo=np.hstack([np.linalg.svd(W['W_o.0'][:,64*a:64*a+64]@(W['W_v.0'][64*a:64*a+64]*w0))[0][:,:3] for a in [1,2,4,5]])
Bo=np.linalg.qr(Bo)[0]
print('overlap Pos vs Bo', round(float(np.linalg.norm(Pos.T@Bo)**2/Bo.shape[1]),2))
d=384
for l in [1,2,3]:
    w=W[f'ln1_w.{l}']
    out=[]
    for h in range(6):
        s=slice(64*h,64*h+64)
        Q=W[f'W_q.{l}'][s]*w; K=W[f'W_k.{l}'][s]*w
        r=lambda M,S: (np.linalg.norm(M@S)**2/np.linalg.norm(M)**2)/(S.shape[1]/d)
        # pos-pos bilinear strength relative
        mpp=np.linalg.norm(Pos.T@Q.T@K@Pos); mall=np.linalg.norm(Q.T@K)
        out.append(f'H{h}: Qpos {r(Q,Pos):.1f} Kpos {r(K,Pos):.1f} Qbo {r(Q,Bo):.1f} Kbo {r(K,Bo):.1f} pos-pos frac {mpp/mall:.2f}')
    print(f'L{l}', ' | '.join(out))
```
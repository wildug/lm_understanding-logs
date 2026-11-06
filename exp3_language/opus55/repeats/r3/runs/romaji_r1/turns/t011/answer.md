```python
import numpy as np
w0=W['ln1_w.0']
OV5=W['W_o.0'][:,320:384]@(W['W_v.0'][320:384]*w0)
_,_,vt5=np.linalg.svd(OV5); P=vt5[:2]
R=np.linalg.qr((P*w0).T)[0].T   # residual-space plane
for l in range(4):
    w=W[f'ln1_w.{l}']
    for h in range(6):
        s=slice(64*h,64*h+64)
        Q=W[f'W_q.{l}'][s]*w; K=W[f'W_k.{l}'][s]*w
        m=R@Q.T@K@R.T/8
        sym=(m+m.T)/2; anti=(m-m.T)/2
        ang=np.degrees(np.arctan2(anti[1,0]*1, (m[0,0]+m[1,1])/2))
        eK=np.linalg.norm(K@R.T)**2/np.linalg.norm(K)**2*192; eQ=np.linalg.norm(Q@R.T)**2/np.linalg.norm(Q)**2*192
        print(l,h,np.round(m,2).tolist(),' rotangle~%.0f'%ang,' K-energy x random %.1f Q %.1f'%(eK,eQ))
```
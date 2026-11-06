```python
import numpy as np
w0=W['ln1_w.0']
def M0(h):
    s=slice(64*h,64*h+64)
    return (W['W_q.0'][s]*w0).T@(W['W_k.0'][s]*w0)
M3=M0(3); Mh0=M0(0)
ev,evec=np.linalg.eig(M3)
idx=np.argsort(-np.abs(ev))
seen=[]
for i in idx[:30]:
    if ev[i].imag<0: continue
    v=evec[:,i]
    B=np.linalg.qr(np.stack([v.real,v.imag],1))[0]
    out=[]
    for name,Mx in [('H3',M3),('H0',Mh0)]:
        m=B.T@Mx@B
        rot=(m[1,0]-m[0,1])/2; tr=(m[0,0]+m[1,1])/2
        out.append(f'{name}: |{np.hypot(rot,tr):.2f}| ang {np.degrees(np.arctan2(rot,tr)):+.0f} aniso {np.linalg.norm((m+m.T)/2-tr*np.eye(2)):.2f}')
    print(f'ev {abs(ev[i]):.2f}@{np.degrees(np.angle(ev[i])):.0f}  ', ' | '.join(out))
```
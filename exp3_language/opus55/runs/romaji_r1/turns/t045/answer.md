```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def head(l,j,gain=True):
    g=W[f'ln1_w.{l}'] if gain else 1.0; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
H=[head(0,j) for j in range(6)]
kst=np.linalg.svd(H[1][1])[2][0]
A=H[3][0].T@H[3][1]/8
ev,V=np.linalg.eig(A); o=np.argsort(-np.abs(ev)); ev=ev[o]; V=V[:,o]
used=set()
for i in range(36):
    if i in used: continue
    e=ev[i]; v=V[:,i]
    if abs(e.imag)>1e-6:
        for k in range(i+1,50):
            if abs(ev[k]-np.conj(e))<1e-6: used.add(k); break
        Pm=np.linalg.qr(np.stack([v.real,v.imag],1))[0]
    else:
        Pm=(v.real/np.linalg.norm(v.real))[:,None]
    print(f"|{abs(e):.3f}| phase {np.degrees(np.angle(e)):7.1f}: k* frac {np.linalg.norm(Pm.T@kst)**2:.3f}")
# L0H0 eigen
A0=H[0][0].T@H[0][1]/8
ev0,V0=np.linalg.eig(A0); o=np.argsort(-np.abs(ev0))[:6]
for i in o:
    v=V0[:,i]; Pm=np.linalg.qr(np.stack([v.real,v.imag],1))[0] if abs(ev0[i].imag)>1e-6 else (v.real/np.linalg.norm(v.real))[:,None]
    print("L0H0 eig",np.round(ev0[i],3),"k* frac",round(float(np.linalg.norm(Pm.T@kst)**2),3))
```
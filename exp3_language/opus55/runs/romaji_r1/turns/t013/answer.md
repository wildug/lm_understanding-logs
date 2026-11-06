```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
Wq3,Wk3,Wv3,Wo3=head(0,3)
A=Wq3.T@Wk3/8
ev,V=np.linalg.eig(A)
o=np.argsort(-np.abs(ev)); ev=ev[o]; V=V[:,o]
planes=[]; used=set()
for i in range(30):
    if i in used: continue
    e=ev[i]; v=V[:,i]
    if abs(e.imag)>1e-6:
        for k in range(i+1,40):
            if abs(ev[k]-np.conj(e))<1e-6: used.add(k); break
        Pm=np.linalg.qr(np.stack([v.real,v.imag],1))[0]
        planes.append((e,Pm))
# orthogonality between planes
Pall=np.hstack([p for _,p in planes])
G=Pall.T@Pall
print("max offdiag overlap between plane bases:",np.abs(G-np.eye(G.shape[0])).max().round(2))
QK={ (l,j): (head(l,j)[0].T@head(l,j)[1]/8) for l in range(4) for j in range(6)}
print("plane | phase in L0H3 | per-head 2x2 block: eigen phase and |eig| (and sym/antisym ratio)")
for idx,(e,Pm) in enumerate(planes[:12]):
    s=f"{idx:2d} L0H3 {np.degrees(abs(np.angle(e))):5.1f} |{abs(e):.3f}| :"
    for key in [(0,0),(0,3),(1,0),(1,4),(2,0),(2,4),(3,0),(3,3),(3,4)]:
        B=Pm.T@QK[key]@Pm
        # B rotation-like? decompose into a*I + b*J + rest
        a=(B[0,0]+B[1,1])/2; b=(B[1,0]-B[0,1])/2
        s+=f" L{key[0]}H{key[1]} {np.degrees(np.arctan2(b,a)):6.1f}/{np.hypot(a,b):.3f}"
    print(s)
```
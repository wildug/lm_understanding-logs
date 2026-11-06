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
planes=[]
used=set()
for i in range(30):
    if i in used: continue
    e=ev[i]; v=V[:,i]
    if abs(e.imag)>1e-6:
        # find conjugate
        for k in range(i+1,40):
            if abs(ev[k]-np.conj(e))<1e-6: used.add(k); break
        Pm=np.linalg.qr(np.stack([v.real,v.imag],1))[0]
    else:
        Pm=(v.real/np.linalg.norm(v.real))[:,None]
    planes.append((e,Pm))
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
vins={j:rowsp(head(0,j)[2],2) for j in [0,1,2,4,5]}
qs={j:rowsp(head(0,j)[0],2) for j in [1,2,4,5]}
ks={j:rowsp(head(0,j)[1],1) for j in [1,2,4,5]}
for e,Pm in planes:
    s=f"eig |{abs(e):.3f}| phase {np.degrees(np.angle(e)):6.1f} dim{Pm.shape[1]}: "
    for j in [1,2,4,5]:
        s+=f" vin{j} {np.linalg.norm(Pm.T@vins[j])**2:.2f}"
    for j in [1,5]:
        s+=f" q{j} {np.linalg.norm(Pm.T@qs[j])**2:.2f}"
    for j in [1,5]:
        s+=f" k{j} {np.linalg.norm(Pm.T@ks[j])**2:.2f}"
    print(s)
```
```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
fn=np.linalg.norm
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
QK={j:(lambda h:h[0].T@h[1])(hd(0,j)) for j in range(6)}
# eigen-planes of L0H5 QK (full 384 space), via 64x64 trick
def planes(j,n=12):
    Wq,Wk,_,_=hd(0,j)
    A=QK[j]
    ev,V=np.linalg.eig(A)  # 384x384, fine
    o=np.argsort(-abs(ev)); ev=ev[o]; V=V[:,o]
    out=[];used=set()
    for i in range(len(ev)):
        if len(out)>=n: break
        if ev[i].imag< -1e-9: continue
        v=V[:,i]
        if abs(ev[i].imag)>1e-9:
            B=np.linalg.qr(np.stack([v.real,v.imag],1))[0]
        else:
            B=(v.real/np.linalg.norm(v.real))[:,None]
        out.append((ev[i],B))
    return out
def form_angle(A,B):
    M=B.T@A@B
    if M.shape[0]==1: return M[0,0],0.0 if M[0,0]>=0 else 180.0
    sym=(M[0,0]+M[1,1])/2; anti=(M[1,0]-M[0,1])/2
    return np.hypot(sym,anti), np.degrees(np.arctan2(anti,sym))
for ref in [5,1]:
    print(f'--- planes of L0H{ref} ---')
    for ev,B in planes(ref,12):
        line=f'eig {abs(ev):5.2f}@{np.degrees(np.angle(ev)):6.1f} dim{B.shape[1]} |'
        for j in range(6):
            mag,ang=form_angle(QK[j],B)
            # sign convention: angle of plane for head j measured in same orientation as ref
            line+=f' H{j}:{mag:5.2f}@{ang:6.1f}'
        print(line)
```
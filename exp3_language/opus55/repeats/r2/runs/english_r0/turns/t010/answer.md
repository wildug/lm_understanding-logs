```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
Ms={}
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo = head_mats(l,j); Ms[(l,j)] = Wq.T@Wk/8
M = Ms[(0,2)]
ev, V = np.linalg.eig(M)
idx = np.argsort(-np.abs(ev)); ev=ev[idx]; V=V[:,idx]
planes=[]
used=set()
for i in range(40):
    if np.abs(ev[i])<0.1: break
    if ev[i].imag < -1e-6: continue
    a = V[:,i].real; b = V[:,i].imag
    if np.linalg.norm(b) < 1e-6:
        P = (a/np.linalg.norm(a))[:,None]
    else:
        P,_ = np.linalg.qr(np.stack([a,b],1))
    planes.append((ev[i],P))
print(len(planes))
def rot(Bm):
    if Bm.shape[0]==1: return Bm[0,0], 0.0
    c = (Bm[0,0]+Bm[1,1])/2; s=(Bm[1,0]-Bm[0,1])/2
    return np.hypot(c,s), np.degrees(np.arctan2(s,c))
for (e,P) in planes:
    line = 'eig %.2f ang %4.0f |' % (abs(e), np.degrees(np.angle(e)))
    for key in [(0,2),(0,3),(1,0),(1,1),(1,2),(1,3),(1,4),(1,5),(2,0),(3,1)]:
        B = P.T@Ms[key]@P
        m,a = rot(B)
        line += ' %d%d:%.2f/%4.0f' % (key[0],key[1], m, a)
    print(line)
```
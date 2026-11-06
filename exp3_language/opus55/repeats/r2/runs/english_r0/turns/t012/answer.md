```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
Wq,Wk,Wv,Wo = head_mats(0,2)
M = Wq.T@Wk/8
ev, V = np.linalg.eig(M)
idx = np.argsort(-np.abs(ev)); ev=ev[idx]; V=V[:,idx]
planes=[]
for i in range(40):
    if np.abs(ev[i])<0.1: break
    if ev[i].imag < -1e-6: continue
    a = V[:,i].real; b = V[:,i].imag
    P = (a/np.linalg.norm(a))[:,None] if np.linalg.norm(b)<1e-6 else np.linalg.qr(np.stack([a,b],1))[0]
    planes.append((ev[i],P))
allP = np.linalg.qr(np.concatenate([P for _,P in planes],1))[0]
print('total plane dims', allP.shape[1])
for j in [0,1,3,4,5,2]:
    q,k,v,o = head_mats(0,j)
    U,s,Vt = np.linalg.svd(o@v)
    out=[]
    for i in range(3):
        r = Vt[i]
        out.append('sv%.2f: allP %.2f [%s]' % (s[i], np.linalg.norm(allP.T@r), ' '.join('%.2f'%np.linalg.norm(P.T@r) for _,P in planes)))
    print(f'L0H{j}'); print('\n'.join('   '+x for x in out))
```
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
mass=[21,99,58,39,184,383]
P=np.eye(384)
for d in mass: P[d,d]=0
for l in [1,2,3]:
    lb=W[f'ln1_b.{l}']
    for j in range(H):
        Wq,Wk,_,_=hp(l,j); B=(Wq.T@Wk/8)
        Bp=P@B@P
        s=np.linalg.svd(Bp,compute_uv=False)
        Bs=(Bp+Bp.T)/2; ev=np.linalg.eigvalsh(Bs)
        sq=slice(j*hd,(j+1)*hd)
        qc=W[f'W_q.{l}'][sq]@lb
        kb=P@(qc@Wk)/8   # non-massive key bias direction
        # fraction of QK explained by top-1 and top-3
        e=s**2/np.sum(s**2)
        print(f'L{l}H{j} nonmassive QK sv {s[:6].round(2)} top1 frac {e[0]:.2f} top5 {e[:5].sum():.2f} | sym eig +{ev[-3:].round(2)} -{ev[:3].round(2)} trace {np.trace(Bp):.2f} | nonmass keybias {np.linalg.norm(kb):.2f}')
```
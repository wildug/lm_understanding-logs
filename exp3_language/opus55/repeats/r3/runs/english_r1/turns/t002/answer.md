```python
import numpy as np
H=6; hd=64; d=384
def heads(l):
    lw=W[f'ln1_w.{l}']
    R=[]
    for j in range(H):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s]*lw; K=W[f'W_k.{l}'][s]*lw; V=W[f'W_v.{l}'][s]*lw; O=W[f'W_o.{l}'][:,s]
        R.append((Q,K,V,O))
    return R
print('ln1_w.0 hist',np.histogram(W['ln1_w.0'],bins=[-0.1,0.02,0.05,0.1,0.2,0.3,0.5,0.7,1.1])[0])
print('ln2_w.0 hist',np.histogram(W['ln2_w.0'],bins=[-0.1,0.02,0.05,0.1,0.2,0.5,0.8,1.1,1.6])[0])
HS=[heads(l) for l in range(4)]
for l in range(4):
    for j,(Q,K,V,O) in enumerate(HS[l]):
        QK=Q.T@K/8
        ev=np.linalg.eigvals(QK); o=np.argsort(-np.abs(ev))[:10]
        print(f'L{l}H{j} QK eig', ' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[o]))
for l in range(4):
    for j,(Q,K,V,O) in enumerate(HS[l]):
        OV=O@V
        ev=np.linalg.eigvals(OV); o=np.argsort(-np.abs(ev))[:8]
        print(f'L{l}H{j} OV eig', ' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[o]), 'sum re/sum abs %.2f'%(ev.real.sum()/np.abs(ev).sum()))
```
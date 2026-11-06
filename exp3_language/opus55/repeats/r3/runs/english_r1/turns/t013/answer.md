```python
import numpy as np
H=6; hd=64; d=384
P=np.eye(d)-np.ones((d,d))/d
def hh(l,j):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*lw)@P, (W[f'W_k.{l}'][s]*lw)@P, (W[f'W_v.{l}'][s]*lw)@P, W[f'W_o.{l}'][:,s]
OV={}
for l in range(4):
    for j in range(6):
        Q,K,V,O=hh(l,j); OV[(l,j)]=O@V
def posfrac(M,k=20):
    ev=np.linalg.eigvals(M); o=np.argsort(-np.abs(ev))[:k]; e=ev[o]
    return e.real.sum()/np.abs(e).sum(), np.abs(e[:3])
print('K-path: eig(QK_h2 @ OV_L0H2) real fraction of top20; also via each L1 head (QK_h2 @ OV_L1h @ OV_L0H2) best')
for l in range(1,4):
    for j in range(6):
        Q,K,V,O=hh(l,j); QK=Q.T@K
        a,mags=posfrac(QK@OV[(0,2)])
        b=posfrac(QK)[0]
        vals=[]
        if l>=2:
            for j1 in range(6):
                vals.append(posfrac(QK@OV[(1,j1)]@OV[(0,2)])[0])
        print(f'L{l}H{j}: QK*OV02 {a:5.2f} |eig| {np.round(mags,3)}  QK alone {b:5.2f}', ('via L1: '+' '.join(f'{v:5.2f}' for v in vals)) if vals else '')
```
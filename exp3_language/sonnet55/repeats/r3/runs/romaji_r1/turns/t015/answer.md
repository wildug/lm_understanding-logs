<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=220,suppress=True)
hd=64;H=6
def QKeff(l,j):
    s=slice(j*hd,(j+1)*hd);gg=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*gg).T@(W[f'W_k.{l}'][s]*gg)/8
for l in [0,1,2,3]:
    for j in range(H):
        M=QKeff(l,j)
        ev=np.linalg.eigvals(M)
        idx=np.argsort(-np.abs(ev))[:24]
        top=ev[idx]
        cplx=np.sum(np.abs(top.imag))/np.sum(np.abs(top))
        realpos=np.sum(top.real[top.real>0]) ; realneg=np.sum(top.real[top.real<0])
        print(f'L{l}H{j} top|ev| {np.round(np.abs(top[:8]),2)} complexness {cplx:.2f} sum Re+ {realpos:.2f} Re- {realneg:.2f} trace {np.trace(M):.2f} fro {np.linalg.norm(M):.2f}')
```
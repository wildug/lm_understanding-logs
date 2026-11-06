<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=220,suppress=True)
hd=64;H=6
def QKeff(l,j):
    s=slice(j*hd,(j+1)*hd);gg=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*gg).T@(W[f'W_k.{l}'][s]*gg)/8
def OVeff(l,j):
    s=slice(j*hd,(j+1)*hd);gg=W[f'ln1_w.{l}']
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*gg)
OV0=OVeff(0,0)
u,s,vt=np.linalg.svd(OV0)
print('H0 OV sv',np.round(s[:20],2))
for r in [8,12,16]:
    Pe=vt[:r].T  # input directions (384 x r)
    print('--- P_est dim',r)
    for l in [0,1,2,3]:
        out=[]
        for j in range(H):
            M=QKeff(l,j)
            B=Pe.T@M@Pe
            frac=np.linalg.norm(B)**2/np.linalg.norm(M)**2
            ev=np.linalg.eigvals(B)
            out.append(f'H{j}: frac {frac/((r/384)**2):.1f}x tr {np.trace(B):+.2f} fro {np.linalg.norm(B):.2f} cplx {np.sum(np.abs(ev.imag))/np.sum(np.abs(ev)):.2f}')
        print(f'L{l}',' | '.join(out))
```
```python
import numpy as np
hd=64
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def QK(l,h):
    s=slice(h*hd,(h+1)*hd); w=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
U,S,Vt=np.linalg.svd(OV(0,2)); T=Vt[:24].T
keyvecs={}
for l in range(1,4):
    for h in range(6):
        s=slice(h*hd,(h+1)*hd); w=W[f'ln1_w.{l}']
        Q=W[f'W_q.{l}'][s]*w;K=W[f'W_k.{l}'][s]*w
        q0=W[f'W_q.{l}'][s]@W[f'ln1_b.{l}']
        g=K.T@q0     # key preference from query bias (residual space)
        gT=T.T@g
        tt=T.T@QK(l,h)@T
        sv=np.linalg.svd(tt,compute_uv=False)
        keyvecs[(l,h)]=gT/np.linalg.norm(gT)
        print(l,h,'|g|',round(float(np.linalg.norm(g)),2),'|gT|',round(float(np.linalg.norm(gT)),2),'tt sv',np.round(sv[:5],2))
ks=list(keyvecs)
M=np.array([[abs(keyvecs[a]@keyvecs[b]) for b in ks] for a in ks])
print(np.round(M,1))
```
```python
import numpy as np
np.set_printoptions(linewidth=200)
H=6; hd=64; d=384
P=np.eye(d)-np.ones((d,d))/d
def hh(l,j):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*lw)@P, (W[f'W_k.{l}'][s]*lw)@P, (W[f'W_v.{l}'][s]*lw)@P, W[f'W_o.{l}'][:,s]
Q,K,V,O=hh(0,2)
Ua,Sa,Vat=np.linalg.svd(Q.T@K)
for na in [14,20,28]:
    Ab=np.linalg.svd(np.hstack([Ua[:,:na],Vat[:na].T]))[0][:,:na]
    PA=np.eye(d)-Ab@Ab.T
    s=np.linalg.svd((O@V)@PA,compute_uv=False)
    print(f'OV02 minus A{na}:',np.round(s[:36],3))
    print('   ratios',np.round(s[:34]/s[1:35],2))
F=(W['W_fc.0']*W['ln2_w.0'])@P
s=np.linalg.svd(F,compute_uv=False); print('Wfc0 ratios',np.round(s[:40]/s[1:41],2))
# L0 V's (all heads) stacked with O to output
for j in range(6):
    Qj,Kj,Vj,Oj=hh(0,j)
```
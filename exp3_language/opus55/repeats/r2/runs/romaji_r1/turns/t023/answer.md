```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
q3,k3,v3,o3=H(0,3); OV3=o3@v3
q0,k0,v0,o0=H(0,0); OV0=o0@v0
q,k,v,o=H(3,3); QK33=q.T@k; Mi=QK33@OV3
# token-reading subspaces
S1=np.linalg.svd(OV3)[2][:32].T           # H3 OV input
S2=np.linalg.svd(OV0)[2][:32].T           # H0 OV input
S3=np.linalg.svd(Mi)[0][:,:32]            # L3H3 query side when matching tokens (query reads current token)
S4=np.linalg.svd(Mi)[2][:32].T            # key side (input of OV3) 
for a,b,n in [(S1,S2,"OV3in vs OV0in"),(S1,S3,"OV3in vs Mi-query"),(S2,S3,"OV0in vs Mi-query"),(S1,S4,"OV3in vs Mi-key")]:
    print(n, np.linalg.svd(a.T@b,compute_uv=False).round(2))
```
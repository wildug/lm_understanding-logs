```python
import numpy as np
hd=64
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
U,S,Vt=np.linalg.svd(W['W_proj.3'])
for k in [22,24,28,30,34]:
    L=U[:,:k]
    row=[]
    for h in range(6):
        O=OV(3,h); f=np.linalg.norm(L.T@O)**2/np.linalg.norm(O)**2
        row.append(round(float(f),3))
    for nm in ['W_proj.2','W_proj.1','W_proj.0']:
        O=W[nm]; row.append((nm[-1],round(float(np.linalg.norm(L.T@O)**2/np.linalg.norm(O)**2),3)))
    print(k,'baseline',round(k/384,3),row)
# singular values of OV(3,h) 
for h in range(6):
    print(h,np.round(np.linalg.svd(OV(3,h),compute_uv=False)[:34],2))
```
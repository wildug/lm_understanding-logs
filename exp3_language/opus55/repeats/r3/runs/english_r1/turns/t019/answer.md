```python
import numpy as np
np.set_printoptions(linewidth=220)
H=6; hd=64; d=384
P=np.eye(d)-np.ones((d,d))/d
def hh(l,j):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*lw)@P, (W[f'W_k.{l}'][s]*lw)@P, (W[f'W_v.{l}'][s]*lw)@P, W[f'W_o.{l}'][:,s]
Q,K,V,O=hh(0,2); OV02=O@V
Ua,Sa,Vat=np.linalg.svd(Q.T@K)
Ab=np.linalg.svd(np.hstack([Ua[:,:20],Vat[:20].T]))[0][:,:20]; PA=np.eye(d)-Ab@Ab.T
u,s,vt=np.linalg.svd(OV02@PA)
F=(W['W_fc.0']*W['ln2_w.0'])@P
for k in [26,30,34,40,50,60]:
    T=vt[:k].T
    s=np.linalg.svd(F@T,compute_uv=False)
    r=s[:-1]/s[1:]; top=np.argsort(-r)[:3]
    print(f'k={k} sv',np.round(s[:34],2),' biggest gaps after idx',top+1,np.round(r[top],2))
# random-subspace baseline for MLP0 read
rng=np.random.default_rng(0); R=np.linalg.qr(rng.standard_normal((d,40)))[0]
print('rand40',np.round(np.linalg.svd(F@R,compute_uv=False)[:34],2))
```
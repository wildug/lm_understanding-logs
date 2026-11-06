```python
import numpy as np
hd=64
g=W['ln1_w.0']
R=np.vstack([W['W_q.0']*g,W['W_k.0']*g,W['W_v.0']*g])
s=np.linalg.svd(R,compute_uv=False)
print("L0 read stack sv:",np.round(s[:60],2))
print(np.round(s[60:200:5],2))
# per matrix
for nm in ['W_q.0','W_k.0','W_v.0']:
    sv=np.linalg.svd(W[nm]*g,compute_uv=False)
    print(nm,np.round(sv[:40],2), "...", np.round(sv[40::40],2))
# per head QK/OV full spectra for L0
for j in range(6):
    s_=slice(j*hd,(j+1)*hd)
    QK=(W['W_q.0'][s_]*g).T@(W['W_k.0'][s_]*g)/8
    OV=W['W_o.0'][:,s_]@(W['W_v.0'][s_]*g)
    a=np.linalg.svd(QK,compute_uv=False); b=np.linalg.svd(OV,compute_uv=False)
    print("L0H",j,"QK sv",np.round(a[[0,1,2,4,8,16,24,32,48,63]],3),"OV sv",np.round(b[[0,1,2,4,8,16,24,32,48,63]],2))
# cos between Wq and Wk rows (same head) for all heads
for l in range(4):
    gl=W[f'ln1_w.{l}']
    out=[]
    for j in range(6):
        s_=slice(j*hd,(j+1)*hd)
        q=W[f'W_q.{l}'][s_]*gl; k=W[f'W_k.{l}'][s_]*gl
        out.append((q*k).sum()/np.linalg.norm(q)/np.linalg.norm(k))
    print("layer",l,"cos(Wq,Wk) per head",np.round(out,2))
```
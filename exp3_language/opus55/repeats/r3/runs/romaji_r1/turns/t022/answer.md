```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
cols=[]
ks={0:20,1:3,2:3,3:45,4:3,5:4}
for a in range(6):
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    u,s,_=np.linalg.svd(OV); cols.append(u[:,:ks[a]])
C=np.linalg.qr(np.hstack(cols))[0]
Fc=W['W_fc.0']*w2
Fr=Fc-Fc@C@C.T
u,s,vt=np.linalg.svd(Fr,full_matrices=False)
Tm=vt[:40].T   # MLP0 reading dirs (residual)
# H3 V reading directions in residual: V3 rows (h=w0*n) -> residual dir rows V3 (n coordinates) 
for a in [0,3]:
    sa=slice(64*a,64*a+64)
    Va=W['W_v.0'][sa]*w0
    Va=Va-Va@C@C.T
    Vs=np.linalg.svd(Va,full_matrices=False)[2][:40].T
    c=np.linalg.svd(Tm[:,:26].T@Vs,compute_uv=False)
    print('H%d V vs MLP0 top26: cos'%a, np.round(c,2))
    c=np.linalg.svd(Tm[:,26:40].T@Vs,compute_uv=False)
    print('   vs MLP0 dims 27-40:', np.round(c,2))
# also with different removal sizes
for kk in [0,40,120]:
    if kk==0: Fr2=Fc
    else:
        allu=np.linalg.qr(np.hstack([np.linalg.svd(W['W_o.0'][:,64*a:64*a+64]@(W['W_v.0'][64*a:64*a+64]*w0))[0][:,:kk//6] for a in range(6)]))[0]
        Fr2=Fc-Fc@allu@allu.T
    print(kk, np.round(np.linalg.svd(Fr2,compute_uv=False)[18:34],2))
```
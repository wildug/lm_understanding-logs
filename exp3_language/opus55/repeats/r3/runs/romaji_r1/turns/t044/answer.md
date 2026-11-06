```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
H3V=W['W_v.0'][192:256]*w0; H0V=W['W_v.0'][0:64]*w0
def rd(M,v): return np.linalg.norm(M@v)/np.linalg.norm(M)*np.sqrt(384)/np.linalg.norm(v)
def removal(thr):
    cols=[]
    for a in range(6):
        sa=slice(64*a,64*a+64)
        OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
        u,s,_=np.linalg.svd(OV); cols.append(u[:,s>thr])
    return np.linalg.qr(np.hstack(cols))[0]
C6=removal(0.6); C2=removal(0.2)
T27=np.linalg.svd(Fc-Fc@C6@C6.T,full_matrices=False)[2][:27].T
T25=np.linalg.svd(Fc-Fc@C2@C2.T,full_matrices=False)[2][:25].T
print('cos T25 vs T27', np.round(np.linalg.svd(T25.T@T27,compute_uv=False),2))
# directions of T27 orthogonal to T25
R=T27-T25@(T25.T@T27)
u,s,vt=np.linalg.svd(R,full_matrices=False)
for i in range(4):
    d=u[:,i]
    print('extra dir',i,'resid sv %.2f'%s[i],' in C2 (removed attn space): %.2f'%np.linalg.norm(C2.T@d)**2, ' H3V %.1f H0V %.1f'%(rd(H3V,d),rd(H0V,d)))
# token-ness of each T25 dir after projecting out C2 vs not
```
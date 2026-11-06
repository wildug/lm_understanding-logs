```python
import numpy as np
d=384
w0=W['ln1_w.0']
def orth(A,k=None):
    u,s,vt=np.linalg.svd(A,full_matrices=False)
    return u[:,:k] if k else u
subs={}
# token subspace estimate: input side of L0H3 OV mapped to residual reading direction
sa=slice(192,256)
OV3=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
u3,s3,vt3=np.linalg.svd(OV3)
subs['tokIn(H3 in,20)']=orth((vt3[:20]*w0).T)
subs['H3out(20)']=u3[:,:20]
OV0=W['W_o.0'][:,0:64]@(W['W_v.0'][0:64]*w0); u0,_,_=np.linalg.svd(OV0); subs['H0out(10)']=u0[:,:10]
OV5=W['W_o.0'][:,320:384]@(W['W_v.0'][320:384]*w0); u5,_,_=np.linalg.svd(OV5); subs['H5out(2)']=u5[:,:2]
up,sp,_=np.linalg.svd(W['W_proj.0']); subs['MLP0out(40)']=up[:,:40]
for l in [1,2]:
    O=W[f'W_o.{l}']; uo,so,_=np.linalg.svd(O); subs[f'L{l}attn out(60)']=uo[:,:60]
    up,sp,_=np.linalg.svd(W[f'W_proj.{l}']); subs[f'MLP{l}out(60)']=up[:,:60]
names=list(subs)
print('cols:',names)
for l in range(1,4):
    w=W[f'ln1_w.{l}']
    for h in range(6):
        s=slice(64*h,64*h+64)
        out=[]
        for kind in 'QKV':
            M=W[f'W_{kind.lower()}.{l}'][s]*w
            r=[ (np.linalg.norm(M@S)**2/np.linalg.norm(M)**2)/(S.shape[1]/d) for S in subs.values()]
            out.append(kind+':'+' '.join(f'{x:4.1f}' for x in r))
        print(f'L{l}H{h}','  '.join(out))
```
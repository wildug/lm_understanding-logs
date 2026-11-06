```python
import numpy as np
d=384
w0=W['ln1_w.0']
def orthc(A):
    q,_=np.linalg.qr(A); return q
sub={}
sa=slice(192,256)
OV3=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0); u3,s3,vt3=np.linalg.svd(OV3)
sub['tok']=orthc((vt3[:20]*w0).T)
sub['H3o']=u3[:,:20]
OV5=W['W_o.0'][:,320:384]@(W['W_v.0'][320:384]*w0); u5,_,vt5=np.linalg.svd(OV5); sub['H5o']=u5[:,:2]
up,_,_=np.linalg.svd(W['W_proj.0']); sub['MLP0']=up[:,:40]
# positional: H3 and H0 QK singular vectors (both sides) in h-space -> residual via *w0
pos=[]
for a in [0,3]:
    s=slice(64*a,64*a+64)
    Q=W['W_q.0'][s]*w0; K=W['W_k.0'][s]*w0
    u,sv,vt=np.linalg.svd(Q.T@K)
    pos+= [u[:,:8]*w0[:,None], vt[:8].T*w0[:,None]]
sub['pos']=orthc(np.hstack(pos))[:, :24]
print({k:v.shape[1] for k,v in sub.items()})
# overlaps between subspaces
for k1 in sub:
    print(k1, {k2: round(float(np.linalg.norm(sub[k1].T@sub[k2])**2/min(sub[k1].shape[1],sub[k2].shape[1])),2) for k2 in sub})
for l in range(1,4):
    w=W[f'ln1_w.{l}']
    for h in range(6):
        s=slice(64*h,64*h+64)
        Q=W[f'W_q.{l}'][s]*w; K=W[f'W_k.{l}'][s]*w
        M=Q.T@K
        ev,evec=np.linalg.eig(M)
        idx=np.argsort(-np.abs(ev))[:6]
        desc=[]
        done=set()
        for i in idx:
            v=evec[:,i]; 
            key=round(abs(ev[i]),4)
            if key in done: continue
            done.add(key)
            Bp=orthc(np.stack([v.real,v.imag],1)) if abs(v.imag).sum()>1e-6 else (v.real/np.linalg.norm(v.real))[:,None]
            fr={k: np.linalg.norm(sub[k].T@Bp)**2/Bp.shape[1] for k in sub}
            desc.append(f'{abs(ev[i]):.1f}@{np.degrees(np.angle(ev[i])):.0f}['+' '.join(f'{k}{fr[k]:.2f}' for k in sub)+']')
        print(f'L{l}H{h}', ' | '.join(desc[:3]))
```
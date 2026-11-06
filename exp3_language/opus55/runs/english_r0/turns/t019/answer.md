```python
import numpy as np
hd=64
w0=W['ln1_w.0']
s2=slice(128,192)
A=(W['W_q.0'][s2]*w0).T@(W['W_k.0'][s2]*w0)
S=(A+A.T)/2
e=np.linalg.eigvalsh(S); print('sym eig top',np.round(np.sort(e)[::-1][:14],2)); print('sym eig bottom',np.round(np.sort(e)[:14],2))
ev,V=np.linalg.eig(A)
o=np.argsort(-np.abs(ev))[:24]
# uniform head read directions
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
R=np.hstack([np.linalg.svd(OV(0,h))[2][:2].T for h in [0,1,4,5]])
R=np.linalg.svd(R)[0][:,:2]
# express R in eigvector basis: use projection onto span of each conjugate pair plane
done=set()
for i in o:
    key=round(abs(ev[i]),3)
    if key in done: continue
    done.add(key)
    vr=np.real(V[:,i]); vi=np.imag(V[:,i])
    B=np.linalg.qr(np.stack([vr,vi],1) if np.linalg.norm(vi)>1e-6 else vr[:,None])[0]
    proj=np.linalg.norm(B.T@R,axis=0)
    print(np.round(ev[i],2),'phase',round(float(np.degrees(np.angle(ev[i]))),0),'R proj',np.round(proj,2))
```